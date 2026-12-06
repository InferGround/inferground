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
static void* _rgb_pad_to_patches_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__rgb_pad_to_patches(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__rgb_pad_to_patches(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[17];
  void* stack_ffi_any = stack;
  if (!((num_args == 9))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_rgb_pad_to_patches: num_args should be 9", (long long)(num_args), (long long)(9));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches: args pointer is NULL");
    return -1;
  }
  int32_t image_raw_concat_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((image_raw_concat_handle_type_index == 0) || (image_raw_concat_handle_type_index == 4)) || (image_raw_concat_handle_type_index == 7)) || (64 <= image_raw_concat_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_raw_concat expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_raw_bytes_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((cu_raw_bytes_handle_type_index == 0) || (cu_raw_bytes_handle_type_index == 4)) || (cu_raw_bytes_handle_type_index == 7)) || (64 <= cu_raw_bytes_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_raw_bytes expected pointer or tensor handle");
    return -1;
  }
  int32_t image_real_sizes_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((image_real_sizes_handle_type_index == 0) || (image_real_sizes_handle_type_index == 4)) || (image_real_sizes_handle_type_index == 7)) || (64 <= image_real_sizes_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_real_sizes expected pointer or tensor handle");
    return -1;
  }
  int32_t images_spatial_crop_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((images_spatial_crop_handle_type_index == 0) || (images_spatial_crop_handle_type_index == 4)) || (images_spatial_crop_handle_type_index == 7)) || (64 <= images_spatial_crop_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input images_spatial_crop expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_seqlens_vit_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((cu_seqlens_vit_handle_type_index == 0) || (cu_seqlens_vit_handle_type_index == 4)) || (cu_seqlens_vit_handle_type_index == 7)) || (64 <= cu_seqlens_vit_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_seqlens_vit expected pointer or tensor handle");
    return -1;
  }
  int32_t mean_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!((((mean_type_index == 3) || (mean_type_index == 1)) || (mean_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches scalar mean expected float");
    return -1;
  }
  int32_t std_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!((((std_type_index == 3) || (std_type_index == 1)) || (std_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches scalar std expected float");
    return -1;
  }
  int32_t pad_color_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!((((pad_color_type_index == 3) || (pad_color_type_index == 1)) || (pad_color_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches scalar pad_color expected float");
    return -1;
  }
  int32_t output_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((output_handle_type_index == 0) || (output_handle_type_index == 4)) || (output_handle_type_index == 7)) || (64 <= output_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input output expected pointer or tensor handle");
    return -1;
  }
  void* image_raw_concat_handle = ((image_raw_concat_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* cu_raw_bytes_handle = ((cu_raw_bytes_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* image_real_sizes_handle = ((image_real_sizes_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* images_spatial_crop_handle = ((images_spatial_crop_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* cu_seqlens_vit_handle = ((cu_seqlens_vit_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  float mean = ((mean_type_index == 3) ? ((float)(((TVMFFIAny*)args)[5].v_float64)) : ((float)(((TVMFFIAny*)args)[5].v_int64)));
  float std = ((std_type_index == 3) ? ((float)(((TVMFFIAny*)args)[6].v_float64)) : ((float)(((TVMFFIAny*)args)[6].v_int64)));
  float pad_color = ((pad_color_type_index == 3) ? ((float)(((TVMFFIAny*)args)[7].v_float64)) : ((float)(((TVMFFIAny*)args)[7].v_int64)));
  void* output_handle = ((output_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  bool _rgb_pad_to_patches_image_raw_concat_is_null = (image_raw_concat_handle == NULL);
  if (!(!_rgb_pad_to_patches_image_raw_concat_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches.image_raw_concat is expected to have non-NULL pointer");
    return -1;
  }
  bool _rgb_pad_to_patches_cu_raw_bytes_is_null = (cu_raw_bytes_handle == NULL);
  if (!(!_rgb_pad_to_patches_cu_raw_bytes_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches.cu_raw_bytes is expected to have non-NULL pointer");
    return -1;
  }
  bool _rgb_pad_to_patches_image_real_sizes_is_null = (image_real_sizes_handle == NULL);
  if (!(!_rgb_pad_to_patches_image_real_sizes_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches.image_real_sizes is expected to have non-NULL pointer");
    return -1;
  }
  bool _rgb_pad_to_patches_images_spatial_crop_is_null = (images_spatial_crop_handle == NULL);
  if (!(!_rgb_pad_to_patches_images_spatial_crop_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches.images_spatial_crop is expected to have non-NULL pointer");
    return -1;
  }
  bool _rgb_pad_to_patches_cu_seqlens_vit_is_null = (cu_seqlens_vit_handle == NULL);
  if (!(!_rgb_pad_to_patches_cu_seqlens_vit_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches.cu_seqlens_vit is expected to have non-NULL pointer");
    return -1;
  }
  bool _rgb_pad_to_patches_output_is_null = (output_handle == NULL);
  if (!(!_rgb_pad_to_patches_output_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rgb_pad_to_patches.output is expected to have non-NULL pointer");
    return -1;
  }
  void* _rgb_pad_to_patches_image_raw_concat_shape = (((DLTensor*)image_raw_concat_handle)[0].shape);
  void* _rgb_pad_to_patches_cu_raw_bytes_shape = (((DLTensor*)cu_raw_bytes_handle)[0].shape);
  void* _rgb_pad_to_patches_image_real_sizes_shape = (((DLTensor*)image_real_sizes_handle)[0].shape);
  void* _rgb_pad_to_patches_images_spatial_crop_shape = (((DLTensor*)images_spatial_crop_handle)[0].shape);
  void* _rgb_pad_to_patches_cu_seqlens_vit_shape = (((DLTensor*)cu_seqlens_vit_handle)[0].shape);
  void* _rgb_pad_to_patches_output_shape = (((DLTensor*)output_handle)[0].shape);
  if (!(((((DLTensor*)image_raw_concat_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_raw_concat ndim mismatch, expected 1", (long long)((((DLTensor*)image_raw_concat_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int64_t total_raw_bytes = ((int64_t*)_rgb_pad_to_patches_image_raw_concat_shape)[0];
  void* _rgb_pad_to_patches_image_raw_concat_strides = (((DLTensor*)image_raw_concat_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)image_raw_concat_handle)[0].device.device_id);
  void* image_raw_concat = (((DLTensor*)image_raw_concat_handle)[0].data);
  if (!(((((DLTensor*)cu_raw_bytes_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_raw_bytes ndim mismatch, expected 1", (long long)((((DLTensor*)cu_raw_bytes_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_imgs = (((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0]) - 1);
  void* _rgb_pad_to_patches_cu_raw_bytes_strides = (((DLTensor*)cu_raw_bytes_handle)[0].strides);
  void* cu_raw_bytes = (((DLTensor*)cu_raw_bytes_handle)[0].data);
  if (!(((((DLTensor*)image_real_sizes_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes ndim mismatch, expected 2", (long long)((((DLTensor*)image_real_sizes_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _rgb_pad_to_patches_image_real_sizes_strides = (((DLTensor*)image_real_sizes_handle)[0].strides);
  void* image_real_sizes = (((DLTensor*)image_real_sizes_handle)[0].data);
  if (!(((((DLTensor*)images_spatial_crop_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop ndim mismatch, expected 2", (long long)((((DLTensor*)images_spatial_crop_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _rgb_pad_to_patches_images_spatial_crop_strides = (((DLTensor*)images_spatial_crop_handle)[0].strides);
  void* images_spatial_crop = (((DLTensor*)images_spatial_crop_handle)[0].data);
  if (!(((((DLTensor*)cu_seqlens_vit_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_seqlens_vit ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlens_vit_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _rgb_pad_to_patches_cu_seqlens_vit_strides = (((DLTensor*)cu_seqlens_vit_handle)[0].strides);
  void* cu_seqlens_vit = (((DLTensor*)cu_seqlens_vit_handle)[0].data);
  if (!(((((DLTensor*)output_handle)[0].ndim) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output ndim mismatch, expected 4", (long long)((((DLTensor*)output_handle)[0].ndim)), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t total_patches = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[0]);
  void* _rgb_pad_to_patches_output_strides = (((DLTensor*)output_handle)[0].strides);
  void* output = (((DLTensor*)output_handle)[0].data);
  if (!(((((((DLTensor*)image_raw_concat_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)image_raw_concat_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)image_raw_concat_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_raw_concat dtype mismatch, expected uint8");
    return -1;
  }
  int32_t condval;
  if ((_rgb_pad_to_patches_image_raw_concat_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_rgb_pad_to_patches_image_raw_concat_strides)[0]);
  }
  if (!(((condval == 1) || (total_raw_bytes == (int64_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_raw_concat strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)image_raw_concat_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_raw_concat byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)image_raw_concat_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_raw_concat_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_raw_concat device_type mismatch, expected cuda", (long long)((((DLTensor*)image_raw_concat_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_raw_bytes == (int64_t)0) || !(image_raw_concat == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_raw_concat data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_raw_bytes_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_raw_bytes_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)cu_raw_bytes_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_raw_bytes dtype mismatch, expected int64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0]) == (num_imgs + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_raw_bytes shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0])), (long long)((num_imgs + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_rgb_pad_to_patches_cu_raw_bytes_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_strides)[0]);
  }
  if (!(((condval_1 == 1) || (num_imgs == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_raw_bytes strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_raw_bytes_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_raw_bytes byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_raw_bytes_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_raw_bytes_handle)[0].device.device_id) == (((DLTensor*)image_raw_concat_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_raw_bytes device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_raw_bytes_handle)[0].device.device_id)), (long long)((((DLTensor*)image_raw_concat_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_raw_bytes_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_raw_bytes device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_raw_bytes_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_imgs == -1) || !(cu_raw_bytes == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_raw_bytes data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)image_real_sizes_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)image_real_sizes_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)image_real_sizes_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_real_sizes dtype mismatch, expected int32");
    return -1;
  }
  if (!(((((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0]) - 1) == ((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes shape[0] violates packed ABI constraint", (long long)((((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0]) - 1)), (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_rgb_pad_to_patches_image_real_sizes_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_strides)[1]);
  }
  if (!((condval_2 == 1))) {
    int32_t condval_3;
    if ((_rgb_pad_to_patches_image_real_sizes_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_rgb_pad_to_patches_image_real_sizes_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_rgb_pad_to_patches_image_real_sizes_strides)[0]);
  }
  if (!(((condval_4 == 2) || (num_imgs == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_real_sizes strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)image_real_sizes_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)image_real_sizes_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_real_sizes_handle)[0].device.device_id) == (((DLTensor*)image_raw_concat_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes device_id violates packed ABI constraint", (long long)((((DLTensor*)image_real_sizes_handle)[0].device.device_id)), (long long)((((DLTensor*)image_raw_concat_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_real_sizes_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input image_real_sizes device_type mismatch, expected cuda", (long long)((((DLTensor*)image_real_sizes_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_imgs == 0) || !(image_real_sizes == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input image_real_sizes data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)images_spatial_crop_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)images_spatial_crop_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)images_spatial_crop_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input images_spatial_crop dtype mismatch, expected int32");
    return -1;
  }
  if (!(((((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0]) - 1) == ((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop shape[0] violates packed ABI constraint", (long long)((((int32_t)((int64_t*)_rgb_pad_to_patches_cu_raw_bytes_shape)[0]) - 1)), (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_rgb_pad_to_patches_images_spatial_crop_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_rgb_pad_to_patches_images_spatial_crop_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_rgb_pad_to_patches_images_spatial_crop_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_rgb_pad_to_patches_images_spatial_crop_strides)[0]);
  }
  if (!(((condval_7 == 2) || (num_imgs == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input images_spatial_crop strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)images_spatial_crop_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)images_spatial_crop_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_spatial_crop_handle)[0].device.device_id) == (((DLTensor*)image_raw_concat_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop device_id violates packed ABI constraint", (long long)((((DLTensor*)images_spatial_crop_handle)[0].device.device_id)), (long long)((((DLTensor*)image_raw_concat_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_spatial_crop_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input images_spatial_crop device_type mismatch, expected cuda", (long long)((((DLTensor*)images_spatial_crop_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_imgs == 0) || !(images_spatial_crop == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input images_spatial_crop data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_seqlens_vit_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlens_vit_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cu_seqlens_vit_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_seqlens_vit dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_cu_seqlens_vit_shape)[0]) == (num_imgs + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_seqlens_vit shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_cu_seqlens_vit_shape)[0])), (long long)((num_imgs + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_rgb_pad_to_patches_cu_seqlens_vit_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_rgb_pad_to_patches_cu_seqlens_vit_strides)[0]);
  }
  if (!(((condval_8 == 1) || (num_imgs == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_seqlens_vit strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlens_vit_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_seqlens_vit byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlens_vit_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_vit_handle)[0].device.device_id) == (((DLTensor*)image_raw_concat_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_seqlens_vit device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_seqlens_vit_handle)[0].device.device_id)), (long long)((((DLTensor*)image_raw_concat_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_vit_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input cu_seqlens_vit device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlens_vit_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_imgs == -1) || !(cu_seqlens_vit == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input cu_seqlens_vit data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)output_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)output_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)output_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input output dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[2]) == 14))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[2])), (long long)(14));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[3]) == 14))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output shape[3] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rgb_pad_to_patches_output_shape)[3])), (long long)(14));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_rgb_pad_to_patches_output_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[3]);
  }
  if (!((condval_9 == 1))) {
    int32_t condval_10;
    if ((_rgb_pad_to_patches_output_strides == NULL)) {
      condval_10 = 1;
    } else {
      condval_10 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[3]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output strides[3] violates packed ABI constraint", (long long)(condval_10), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_rgb_pad_to_patches_output_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[2]);
  }
  if (!((condval_11 == 14))) {
    int32_t condval_12;
    if ((_rgb_pad_to_patches_output_strides == NULL)) {
      condval_12 = 1;
    } else {
      condval_12 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output strides[2] violates packed ABI constraint", (long long)(condval_12), (long long)(14));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_rgb_pad_to_patches_output_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[1]);
  }
  if (!((condval_13 == 196))) {
    int32_t condval_14;
    if ((_rgb_pad_to_patches_output_strides == NULL)) {
      condval_14 = 1;
    } else {
      condval_14 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output strides[1] violates packed ABI constraint", (long long)(condval_14), (long long)(196));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((_rgb_pad_to_patches_output_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_rgb_pad_to_patches_output_strides)[0]);
  }
  if (!(((condval_15 == 588) || (total_patches == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input output strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)output_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)output_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)output_handle)[0].device.device_id) == (((DLTensor*)image_raw_concat_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output device_id violates packed ABI constraint", (long long)((((DLTensor*)output_handle)[0].device.device_id)), (long long)((((DLTensor*)image_raw_concat_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)output_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rgb_pad_to_patches input output device_type mismatch, expected cuda", (long long)((((DLTensor*)output_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_patches == 0) || !(output == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rgb_pad_to_patches input output data pointer is NULL");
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
  if (cu_raw_bytes == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cu_raw_bytes;
  if (cu_seqlens_vit == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = cu_seqlens_vit;
  if (image_raw_concat == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = image_raw_concat;
  if (image_real_sizes == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = image_real_sizes;
  if (images_spatial_crop == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = images_spatial_crop;
  if (output == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = output;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 3;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_float64) = ((double)mean);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)num_imgs);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 3;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_float64) = ((double)pad_color);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 3;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_float64) = ((double)std);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)total_patches);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = total_raw_bytes;
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)total_patches);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = (int64_t)0;
  if (_rgb_pad_to_patches_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_rgb_pad_to_patches_kernel", &_rgb_pad_to_patches_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_rgb_pad_to_patches_kernel_packed, (TVMFFIAny*) stack_ffi_any, 16, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__rgb_pad_to_patches(self, args, num_args, result);
}
