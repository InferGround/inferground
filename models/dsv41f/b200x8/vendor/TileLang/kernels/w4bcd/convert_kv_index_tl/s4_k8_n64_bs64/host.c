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
static void* _convert_kv_index_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__convert_kv_index(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__convert_kv_index(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[10];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_convert_kv_index: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_convert_kv_index: args pointer is NULL");
    return -1;
  }
  int32_t topk_idxs_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((topk_idxs_handle_type_index == 0) || (topk_idxs_handle_type_index == 4)) || (topk_idxs_handle_type_index == 7)) || (64 <= topk_idxs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input topk_idxs expected pointer or tensor handle");
    return -1;
  }
  int32_t context_lens_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((context_lens_handle_type_index == 0) || (context_lens_handle_type_index == 4)) || (context_lens_handle_type_index == 7)) || (64 <= context_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input context_lens expected pointer or tensor handle");
    return -1;
  }
  int32_t block_tables_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((block_tables_handle_type_index == 0) || (block_tables_handle_type_index == 4)) || (block_tables_handle_type_index == 7)) || (64 <= block_tables_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input block_tables expected pointer or tensor handle");
    return -1;
  }
  void* topk_idxs_handle = ((topk_idxs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* context_lens_handle = ((context_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* block_tables_handle = ((block_tables_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  bool _convert_kv_index_topk_idxs_is_null = (topk_idxs_handle == NULL);
  if (!(!_convert_kv_index_topk_idxs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_convert_kv_index.topk_idxs is expected to have non-NULL pointer");
    return -1;
  }
  bool _convert_kv_index_context_lens_is_null = (context_lens_handle == NULL);
  if (!(!_convert_kv_index_context_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_convert_kv_index.context_lens is expected to have non-NULL pointer");
    return -1;
  }
  bool _convert_kv_index_block_tables_is_null = (block_tables_handle == NULL);
  if (!(!_convert_kv_index_block_tables_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_convert_kv_index.block_tables is expected to have non-NULL pointer");
    return -1;
  }
  void* _convert_kv_index_topk_idxs_shape = (((DLTensor*)topk_idxs_handle)[0].shape);
  void* _convert_kv_index_context_lens_shape = (((DLTensor*)context_lens_handle)[0].shape);
  void* _convert_kv_index_block_tables_shape = (((DLTensor*)block_tables_handle)[0].shape);
  if (!(((((DLTensor*)topk_idxs_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs ndim mismatch, expected 3", (long long)((((DLTensor*)topk_idxs_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable b requires at least one non-null buffer among: _convert_kv_index.topk_idxs, _convert_kv_index.context_lens, _convert_kv_index.block_tables");
    return -1;
  }
  int32_t b = ((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[0]);
  void* _convert_kv_index_topk_idxs_strides = (((DLTensor*)topk_idxs_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)topk_idxs_handle)[0].device.device_id);
  void* topk_idxs = (((DLTensor*)topk_idxs_handle)[0].data);
  if (!(((((DLTensor*)context_lens_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens ndim mismatch, expected 2", (long long)((((DLTensor*)context_lens_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _convert_kv_index_context_lens_strides = (((DLTensor*)context_lens_handle)[0].strides);
  void* context_lens = (((DLTensor*)context_lens_handle)[0].data);
  if (!(((((DLTensor*)block_tables_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables ndim mismatch, expected 2", (long long)((((DLTensor*)block_tables_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _convert_kv_index_block_tables_strides = (((DLTensor*)block_tables_handle)[0].strides);
  void* block_tables = (((DLTensor*)block_tables_handle)[0].data);
  if (!(((((((DLTensor*)topk_idxs_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)topk_idxs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)topk_idxs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input topk_idxs dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[2]) == 8))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[2])), (long long)(8));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((_convert_kv_index_topk_idxs_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_convert_kv_index_topk_idxs_strides)[2]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((_convert_kv_index_topk_idxs_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)_convert_kv_index_topk_idxs_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs strides[2] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_convert_kv_index_topk_idxs_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_convert_kv_index_topk_idxs_strides)[1]);
  }
  if (!((condval_2 == 8))) {
    int32_t condval_3;
    if ((_convert_kv_index_topk_idxs_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)_convert_kv_index_topk_idxs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(8));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_convert_kv_index_topk_idxs_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_convert_kv_index_topk_idxs_strides)[0]);
  }
  if (!(((condval_4 == 32) || (b == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input topk_idxs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)topk_idxs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)topk_idxs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)topk_idxs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input topk_idxs device_type mismatch, expected cuda", (long long)((((DLTensor*)topk_idxs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((b == 0) || !(topk_idxs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input topk_idxs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)context_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)context_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)context_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input context_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[0]) == ((int32_t)((int64_t*)_convert_kv_index_context_lens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[0])), (long long)(((int32_t)((int64_t*)_convert_kv_index_context_lens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_convert_kv_index_context_lens_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_convert_kv_index_context_lens_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_convert_kv_index_context_lens_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_convert_kv_index_context_lens_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_convert_kv_index_context_lens_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_convert_kv_index_context_lens_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_convert_kv_index_context_lens_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_convert_kv_index_context_lens_strides)[0]);
  }
  if (!(((condval_7 == 4) || (b == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input context_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)context_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)context_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)context_lens_handle)[0].device.device_id) == (((DLTensor*)topk_idxs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)context_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)topk_idxs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)context_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input context_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)context_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((b == 0) || !(context_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input context_lens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)block_tables_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)block_tables_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)block_tables_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input block_tables dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[0]) == ((int32_t)((int64_t*)_convert_kv_index_block_tables_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_convert_kv_index_topk_idxs_shape)[0])), (long long)(((int32_t)((int64_t*)_convert_kv_index_block_tables_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_convert_kv_index_block_tables_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_convert_kv_index_block_tables_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_convert_kv_index_block_tables_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_convert_kv_index_block_tables_strides)[1]);
  }
  if (!((condval_8 == 1))) {
    int32_t condval_9;
    if ((_convert_kv_index_block_tables_strides == NULL)) {
      condval_9 = 1;
    } else {
      condval_9 = ((int32_t)((int64_t*)_convert_kv_index_block_tables_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables strides[1] violates packed ABI constraint", (long long)(condval_9), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_convert_kv_index_block_tables_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_convert_kv_index_block_tables_strides)[0]);
  }
  if (!(((condval_10 == 64) || (b == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input block_tables strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)block_tables_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)block_tables_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_tables_handle)[0].device.device_id) == (((DLTensor*)topk_idxs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables device_id violates packed ABI constraint", (long long)((((DLTensor*)block_tables_handle)[0].device.device_id)), (long long)((((DLTensor*)topk_idxs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_tables_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _convert_kv_index input block_tables device_type mismatch, expected cuda", (long long)((((DLTensor*)block_tables_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((b == 0) || !(block_tables == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _convert_kv_index input block_tables data pointer is NULL");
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
  if (block_tables == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = block_tables;
  if (context_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = context_lens;
  if (topk_idxs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = topk_idxs;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)b);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)4);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)b);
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
  if (_convert_kv_index_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_convert_kv_index_kernel", &_convert_kv_index_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_convert_kv_index_kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__convert_kv_index(self, args, num_args, result);
}
