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
static void* _replace_input_embeds_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__replace_input_embeds(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__replace_input_embeds(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[15];
  void* stack_ffi_any = stack;
  if (!((num_args == 7))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_replace_input_embeds: num_args should be 7", (long long)(num_args), (long long)(7));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds: args pointer is NULL");
    return -1;
  }
  int32_t input_embeds_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((input_embeds_handle_type_index == 0) || (input_embeds_handle_type_index == 4)) || (input_embeds_handle_type_index == 7)) || (64 <= input_embeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_embeds expected pointer or tensor handle");
    return -1;
  }
  int32_t input_ids_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((input_ids_handle_type_index == 0) || (input_ids_handle_type_index == 4)) || (input_ids_handle_type_index == 7)) || (64 <= input_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t images_embeds_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((images_embeds_handle_type_index == 0) || (images_embeds_handle_type_index == 4)) || (images_embeds_handle_type_index == 7)) || (64 <= images_embeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input images_embeds expected pointer or tensor handle");
    return -1;
  }
  int32_t image_token_id_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((image_token_id_type_index == 1) || (image_token_id_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds scalar image_token_id expected integer");
    return -1;
  }
  int32_t image_token_offset_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((image_token_offset_handle_type_index == 0) || (image_token_offset_handle_type_index == 4)) || (image_token_offset_handle_type_index == 7)) || (64 <= image_token_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_token_offset expected pointer or tensor handle");
    return -1;
  }
  int32_t image_pad_token_ids_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((image_pad_token_ids_handle_type_index == 0) || (image_pad_token_ids_handle_type_index == 4)) || (image_pad_token_ids_handle_type_index == 7)) || (64 <= image_pad_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t image_pad_embeds_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((image_pad_embeds_handle_type_index == 0) || (image_pad_embeds_handle_type_index == 4)) || (image_pad_embeds_handle_type_index == 7)) || (64 <= image_pad_embeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_embeds expected pointer or tensor handle");
    return -1;
  }
  void* input_embeds_handle = ((input_embeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* input_ids_handle = ((input_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* images_embeds_handle = ((images_embeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  int32_t image_token_id = ((int32_t)(((TVMFFIAny*)args)[3].v_int64));
  void* image_token_offset_handle = ((image_token_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* image_pad_token_ids_handle = ((image_pad_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* image_pad_embeds_handle = ((image_pad_embeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  bool _replace_input_embeds_input_embeds_is_null = (input_embeds_handle == NULL);
  if (!(!_replace_input_embeds_input_embeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds.input_embeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _replace_input_embeds_input_ids_is_null = (input_ids_handle == NULL);
  if (!(!_replace_input_embeds_input_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds.input_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _replace_input_embeds_images_embeds_is_null = (images_embeds_handle == NULL);
  if (!(!_replace_input_embeds_images_embeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds.images_embeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _replace_input_embeds_image_token_offset_is_null = (image_token_offset_handle == NULL);
  if (!(!_replace_input_embeds_image_token_offset_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds.image_token_offset is expected to have non-NULL pointer");
    return -1;
  }
  bool _replace_input_embeds_image_pad_token_ids_is_null = (image_pad_token_ids_handle == NULL);
  if (!(!_replace_input_embeds_image_pad_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds.image_pad_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _replace_input_embeds_image_pad_embeds_is_null = (image_pad_embeds_handle == NULL);
  if (!(!_replace_input_embeds_image_pad_embeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_replace_input_embeds.image_pad_embeds is expected to have non-NULL pointer");
    return -1;
  }
  void* _replace_input_embeds_input_embeds_shape = (((DLTensor*)input_embeds_handle)[0].shape);
  void* _replace_input_embeds_input_ids_shape = (((DLTensor*)input_ids_handle)[0].shape);
  void* _replace_input_embeds_images_embeds_shape = (((DLTensor*)images_embeds_handle)[0].shape);
  void* _replace_input_embeds_image_token_offset_shape = (((DLTensor*)image_token_offset_handle)[0].shape);
  void* _replace_input_embeds_image_pad_token_ids_shape = (((DLTensor*)image_pad_token_ids_handle)[0].shape);
  void* _replace_input_embeds_image_pad_embeds_shape = (((DLTensor*)image_pad_embeds_handle)[0].shape);
  if (!(((((DLTensor*)input_embeds_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_embeds ndim mismatch, expected 2", (long long)((((DLTensor*)input_embeds_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: _replace_input_embeds.input_embeds, _replace_input_embeds.input_ids, _replace_input_embeds.image_token_offset");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[0]);
  void* _replace_input_embeds_input_embeds_strides = (((DLTensor*)input_embeds_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)input_embeds_handle)[0].device.device_id);
  void* input_embeds = (((DLTensor*)input_embeds_handle)[0].data);
  if (!(((((DLTensor*)input_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_ids ndim mismatch, expected 1", (long long)((((DLTensor*)input_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _replace_input_embeds_input_ids_strides = (((DLTensor*)input_ids_handle)[0].strides);
  void* input_ids = (((DLTensor*)input_ids_handle)[0].data);
  if (!(((((DLTensor*)images_embeds_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input images_embeds ndim mismatch, expected 2", (long long)((((DLTensor*)images_embeds_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t img_tokens = ((int32_t)((int64_t*)_replace_input_embeds_images_embeds_shape)[0]);
  void* _replace_input_embeds_images_embeds_strides = (((DLTensor*)images_embeds_handle)[0].strides);
  void* images_embeds = (((DLTensor*)images_embeds_handle)[0].data);
  if (!(((((DLTensor*)image_token_offset_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_token_offset ndim mismatch, expected 1", (long long)((((DLTensor*)image_token_offset_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _replace_input_embeds_image_token_offset_strides = (((DLTensor*)image_token_offset_handle)[0].strides);
  void* image_token_offset = (((DLTensor*)image_token_offset_handle)[0].data);
  if (!(((((DLTensor*)image_pad_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)image_pad_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_pad_tokens requires at least one non-null buffer among: _replace_input_embeds.image_pad_token_ids, _replace_input_embeds.image_pad_embeds");
    return -1;
  }
  int32_t num_pad_tokens = ((int32_t)((int64_t*)_replace_input_embeds_image_pad_token_ids_shape)[0]);
  void* _replace_input_embeds_image_pad_token_ids_strides = (((DLTensor*)image_pad_token_ids_handle)[0].strides);
  void* image_pad_token_ids = (((DLTensor*)image_pad_token_ids_handle)[0].data);
  if (!(((((DLTensor*)image_pad_embeds_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds ndim mismatch, expected 2", (long long)((((DLTensor*)image_pad_embeds_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _replace_input_embeds_image_pad_embeds_strides = (((DLTensor*)image_pad_embeds_handle)[0].strides);
  void* image_pad_embeds = (((DLTensor*)image_pad_embeds_handle)[0].data);
  if (!(((((((DLTensor*)input_embeds_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)input_embeds_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)input_embeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_embeds dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_embeds shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((_replace_input_embeds_input_embeds_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_replace_input_embeds_input_embeds_strides)[1]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((_replace_input_embeds_input_embeds_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)_replace_input_embeds_input_embeds_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_embeds strides[1] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_replace_input_embeds_input_embeds_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_replace_input_embeds_input_embeds_strides)[0]);
  }
  if (!(((condval_2 == 4096) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_embeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)input_embeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_embeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)input_embeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)input_embeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_embeds device_type mismatch, expected cuda", (long long)((((DLTensor*)input_embeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(input_embeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_embeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)input_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)input_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)input_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[0]) == ((int32_t)((int64_t*)_replace_input_embeds_input_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[0])), (long long)(((int32_t)((int64_t*)_replace_input_embeds_input_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_replace_input_embeds_input_ids_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_replace_input_embeds_input_ids_strides)[0]);
  }
  if (!(((condval_3 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)input_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)input_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)input_ids_handle)[0].device.device_id) == (((DLTensor*)input_embeds_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)input_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)input_embeds_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)input_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input input_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)input_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(input_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input input_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)images_embeds_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)images_embeds_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)images_embeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input images_embeds dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_replace_input_embeds_images_embeds_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input images_embeds shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_replace_input_embeds_images_embeds_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_replace_input_embeds_images_embeds_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_replace_input_embeds_images_embeds_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_replace_input_embeds_images_embeds_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_replace_input_embeds_images_embeds_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input images_embeds strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_replace_input_embeds_images_embeds_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_replace_input_embeds_images_embeds_strides)[0]);
  }
  if (!(((condval_6 == 4096) || (img_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input images_embeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)images_embeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input images_embeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)images_embeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_embeds_handle)[0].device.device_id) == (((DLTensor*)input_embeds_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input images_embeds device_id violates packed ABI constraint", (long long)((((DLTensor*)images_embeds_handle)[0].device.device_id)), (long long)((((DLTensor*)input_embeds_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_embeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input images_embeds device_type mismatch, expected cuda", (long long)((((DLTensor*)images_embeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((img_tokens == 0) || !(images_embeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input images_embeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)image_token_offset_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)image_token_offset_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)image_token_offset_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_token_offset dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[0]) == ((int32_t)((int64_t*)_replace_input_embeds_image_token_offset_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_token_offset shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_replace_input_embeds_input_embeds_shape)[0])), (long long)(((int32_t)((int64_t*)_replace_input_embeds_image_token_offset_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_replace_input_embeds_image_token_offset_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_replace_input_embeds_image_token_offset_strides)[0]);
  }
  if (!(((condval_7 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_token_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)image_token_offset_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_token_offset byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)image_token_offset_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_token_offset_handle)[0].device.device_id) == (((DLTensor*)input_embeds_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_token_offset device_id violates packed ABI constraint", (long long)((((DLTensor*)image_token_offset_handle)[0].device.device_id)), (long long)((((DLTensor*)input_embeds_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_token_offset_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_token_offset device_type mismatch, expected cuda", (long long)((((DLTensor*)image_token_offset_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(image_token_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_token_offset data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)image_pad_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)image_pad_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)image_pad_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_token_ids dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_8;
  if ((_replace_input_embeds_image_pad_token_ids_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_replace_input_embeds_image_pad_token_ids_strides)[0]);
  }
  if (!(((condval_8 == 1) || (num_pad_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)image_pad_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)image_pad_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_pad_token_ids_handle)[0].device.device_id) == (((DLTensor*)input_embeds_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)image_pad_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)input_embeds_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_pad_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)image_pad_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_pad_tokens == 0) || !(image_pad_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)image_pad_embeds_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)image_pad_embeds_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)image_pad_embeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_embeds dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_replace_input_embeds_image_pad_token_ids_shape)[0]) == ((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_replace_input_embeds_image_pad_token_ids_shape)[0])), (long long)(((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_replace_input_embeds_image_pad_embeds_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_strides)[1]);
  }
  if (!((condval_9 == 1))) {
    int32_t condval_10;
    if ((_replace_input_embeds_image_pad_embeds_strides == NULL)) {
      condval_10 = 1;
    } else {
      condval_10 = ((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds strides[1] violates packed ABI constraint", (long long)(condval_10), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_replace_input_embeds_image_pad_embeds_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_replace_input_embeds_image_pad_embeds_strides)[0]);
  }
  if (!(((condval_11 == 4096) || (num_pad_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_embeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)image_pad_embeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)image_pad_embeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_pad_embeds_handle)[0].device.device_id) == (((DLTensor*)input_embeds_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds device_id violates packed ABI constraint", (long long)((((DLTensor*)image_pad_embeds_handle)[0].device.device_id)), (long long)((((DLTensor*)input_embeds_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_pad_embeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _replace_input_embeds input image_pad_embeds device_type mismatch, expected cuda", (long long)((((DLTensor*)image_pad_embeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_pad_tokens == 0) || !(image_pad_embeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _replace_input_embeds input image_pad_embeds data pointer is NULL");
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
  if (image_pad_embeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = image_pad_embeds;
  if (image_pad_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = image_pad_token_ids;
  if (image_token_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = image_token_offset;
  if (images_embeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = images_embeds;
  if (input_embeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = input_embeds;
  if (input_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = input_ids;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)image_token_id);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)img_tokens);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)num_pad_tokens);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = (int64_t)0;
  if (_replace_input_embeds_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_replace_input_embeds_kernel", &_replace_input_embeds_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_replace_input_embeds_kernel_packed, (TVMFFIAny*) stack_ffi_any, 14, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__replace_input_embeds(self, args, num_args, result);
}
