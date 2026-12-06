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
static void* _batch_downsample_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__batch_downsample(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__batch_downsample(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[14];
  void* stack_ffi_any = stack;
  if (!((num_args == 7))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_batch_downsample: num_args should be 7", (long long)(num_args), (long long)(7));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample: args pointer is NULL");
    return -1;
  }
  int32_t images_feature_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((images_feature_handle_type_index == 0) || (images_feature_handle_type_index == 4)) || (images_feature_handle_type_index == 7)) || (64 <= images_feature_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_feature expected pointer or tensor handle");
    return -1;
  }
  int32_t images_id_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((images_id_handle_type_index == 0) || (images_id_handle_type_index == 4)) || (images_id_handle_type_index == 7)) || (64 <= images_id_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_id expected pointer or tensor handle");
    return -1;
  }
  int32_t images_spatial_crop_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((images_spatial_crop_handle_type_index == 0) || (images_spatial_crop_handle_type_index == 4)) || (images_spatial_crop_handle_type_index == 7)) || (64 <= images_spatial_crop_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_spatial_crop expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_seqlen_downsp_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((cu_seqlen_downsp_handle_type_index == 0) || (cu_seqlen_downsp_handle_type_index == 4)) || (cu_seqlen_downsp_handle_type_index == 7)) || (64 <= cu_seqlen_downsp_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen_downsp expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_seqlen_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((cu_seqlen_handle_type_index == 0) || (cu_seqlen_handle_type_index == 4)) || (cu_seqlen_handle_type_index == 7)) || (64 <= cu_seqlen_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen expected pointer or tensor handle");
    return -1;
  }
  int32_t images_embeds_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((images_embeds_handle_type_index == 0) || (images_embeds_handle_type_index == 4)) || (images_embeds_handle_type_index == 7)) || (64 <= images_embeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds expected pointer or tensor handle");
    return -1;
  }
  int32_t images_embeds_sum_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((images_embeds_sum_handle_type_index == 0) || (images_embeds_sum_handle_type_index == 4)) || (images_embeds_sum_handle_type_index == 7)) || (64 <= images_embeds_sum_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum expected pointer or tensor handle");
    return -1;
  }
  void* images_feature_handle = ((images_feature_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* images_id_handle = ((images_id_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* images_spatial_crop_handle = ((images_spatial_crop_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* cu_seqlen_downsp_handle = ((cu_seqlen_downsp_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* cu_seqlen_handle = ((cu_seqlen_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* images_embeds_handle = ((images_embeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* images_embeds_sum_handle = ((images_embeds_sum_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  bool _batch_downsample_images_feature_is_null = (images_feature_handle == NULL);
  if (!(!_batch_downsample_images_feature_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample.images_feature is expected to have non-NULL pointer");
    return -1;
  }
  bool _batch_downsample_images_id_is_null = (images_id_handle == NULL);
  if (!(!_batch_downsample_images_id_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample.images_id is expected to have non-NULL pointer");
    return -1;
  }
  bool _batch_downsample_images_spatial_crop_is_null = (images_spatial_crop_handle == NULL);
  if (!(!_batch_downsample_images_spatial_crop_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample.images_spatial_crop is expected to have non-NULL pointer");
    return -1;
  }
  bool _batch_downsample_cu_seqlen_downsp_is_null = (cu_seqlen_downsp_handle == NULL);
  if (!(!_batch_downsample_cu_seqlen_downsp_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample.cu_seqlen_downsp is expected to have non-NULL pointer");
    return -1;
  }
  bool _batch_downsample_cu_seqlen_is_null = (cu_seqlen_handle == NULL);
  if (!(!_batch_downsample_cu_seqlen_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample.cu_seqlen is expected to have non-NULL pointer");
    return -1;
  }
  bool _batch_downsample_images_embeds_is_null = (images_embeds_handle == NULL);
  if (!(!_batch_downsample_images_embeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_batch_downsample.images_embeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _batch_downsample_images_embeds_sum_is_null = (images_embeds_sum_handle == NULL);
  void* _batch_downsample_images_feature_shape = (((DLTensor*)images_feature_handle)[0].shape);
  void* _batch_downsample_images_id_shape = (((DLTensor*)images_id_handle)[0].shape);
  void* _batch_downsample_images_spatial_crop_shape = (((DLTensor*)images_spatial_crop_handle)[0].shape);
  void* _batch_downsample_cu_seqlen_downsp_shape = (((DLTensor*)cu_seqlen_downsp_handle)[0].shape);
  void* _batch_downsample_cu_seqlen_shape = (((DLTensor*)cu_seqlen_handle)[0].shape);
  void* _batch_downsample_images_embeds_shape = (((DLTensor*)images_embeds_handle)[0].shape);
  void* condval;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval = (((DLTensor*)images_embeds_sum_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _batch_downsample_images_embeds_sum_shape = condval;
  if (!(((((DLTensor*)images_feature_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_feature ndim mismatch, expected 2", (long long)((((DLTensor*)images_feature_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_patches = ((int32_t)((int64_t*)_batch_downsample_images_feature_shape)[0]);
  void* _batch_downsample_images_feature_strides = (((DLTensor*)images_feature_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)images_feature_handle)[0].device.device_id);
  void* images_feature = (((DLTensor*)images_feature_handle)[0].data);
  if (!(((((DLTensor*)images_id_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_id ndim mismatch, expected 1", (long long)((((DLTensor*)images_id_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_downsampled_patch requires at least one non-null buffer among: _batch_downsample.images_id, _batch_downsample.images_embeds, _batch_downsample.images_embeds_sum");
    return -1;
  }
  int32_t num_downsampled_patch = ((int32_t)((int64_t*)_batch_downsample_images_id_shape)[0]);
  void* _batch_downsample_images_id_strides = (((DLTensor*)images_id_handle)[0].strides);
  void* images_id = (((DLTensor*)images_id_handle)[0].data);
  if (!(((((DLTensor*)images_spatial_crop_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_spatial_crop ndim mismatch, expected 2", (long long)((((DLTensor*)images_spatial_crop_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_img = ((int32_t)((int64_t*)_batch_downsample_images_spatial_crop_shape)[0]);
  void* _batch_downsample_images_spatial_crop_strides = (((DLTensor*)images_spatial_crop_handle)[0].strides);
  void* images_spatial_crop = (((DLTensor*)images_spatial_crop_handle)[0].data);
  if (!(((((DLTensor*)cu_seqlen_downsp_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen_downsp ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlen_downsp_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _batch_downsample_cu_seqlen_downsp_strides = (((DLTensor*)cu_seqlen_downsp_handle)[0].strides);
  void* cu_seqlen_downsp = (((DLTensor*)cu_seqlen_downsp_handle)[0].data);
  if (!(((((DLTensor*)cu_seqlen_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlen_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _batch_downsample_cu_seqlen_strides = (((DLTensor*)cu_seqlen_handle)[0].strides);
  void* cu_seqlen = (((DLTensor*)cu_seqlen_handle)[0].data);
  if (!(((((DLTensor*)images_embeds_handle)[0].ndim) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds ndim mismatch, expected 4", (long long)((((DLTensor*)images_embeds_handle)[0].ndim)), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _batch_downsample_images_embeds_strides = (((DLTensor*)images_embeds_handle)[0].strides);
  void* images_embeds = (((DLTensor*)images_embeds_handle)[0].data);
  if (!((_batch_downsample_images_embeds_sum_is_null || ((((DLTensor*)images_embeds_sum_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum ndim mismatch, expected 2");
    return -1;
  }
  void* condval_1;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_1 = (((DLTensor*)images_embeds_sum_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _batch_downsample_images_embeds_sum_strides = condval_1;
  void* condval_2;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_2 = (((DLTensor*)images_embeds_sum_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* images_embeds_sum = condval_2;
  if (!(((((((DLTensor*)images_feature_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)images_feature_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)images_feature_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_feature dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_images_feature_shape)[1]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_feature shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_images_feature_shape)[1])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_batch_downsample_images_feature_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_batch_downsample_images_feature_strides)[1]);
  }
  if (!((condval_3 == 1))) {
    int32_t condval_4;
    if ((_batch_downsample_images_feature_strides == NULL)) {
      condval_4 = 1;
    } else {
      condval_4 = ((int32_t)((int64_t*)_batch_downsample_images_feature_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_feature strides[1] violates packed ABI constraint", (long long)(condval_4), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_batch_downsample_images_feature_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_batch_downsample_images_feature_strides)[0]);
  }
  if (!(((condval_5 == 1024) || (num_patches == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_feature strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)images_feature_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_feature byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)images_feature_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_feature_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_feature device_type mismatch, expected cuda", (long long)((((DLTensor*)images_feature_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_patches == 0) || !(images_feature == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_feature data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)images_id_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)images_id_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)images_id_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_id dtype mismatch, expected int64");
    return -1;
  }
  int32_t condval_6;
  if ((_batch_downsample_images_id_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_batch_downsample_images_id_strides)[0]);
  }
  if (!(((condval_6 == 1) || (num_downsampled_patch == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_id strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)images_id_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_id byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)images_id_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_id_handle)[0].device.device_id) == (((DLTensor*)images_feature_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_id device_id violates packed ABI constraint", (long long)((((DLTensor*)images_id_handle)[0].device.device_id)), (long long)((((DLTensor*)images_feature_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_id_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_id device_type mismatch, expected cuda", (long long)((((DLTensor*)images_id_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_downsampled_patch == 0) || !(images_id == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_id data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)images_spatial_crop_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)images_spatial_crop_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)images_spatial_crop_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_spatial_crop dtype mismatch, expected int64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_images_spatial_crop_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_spatial_crop shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_images_spatial_crop_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_batch_downsample_images_spatial_crop_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_batch_downsample_images_spatial_crop_strides)[1]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_batch_downsample_images_spatial_crop_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_batch_downsample_images_spatial_crop_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_spatial_crop strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_batch_downsample_images_spatial_crop_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_batch_downsample_images_spatial_crop_strides)[0]);
  }
  if (!(((condval_9 == 2) || (num_img == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_spatial_crop strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)images_spatial_crop_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_spatial_crop byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)images_spatial_crop_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_spatial_crop_handle)[0].device.device_id) == (((DLTensor*)images_feature_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_spatial_crop device_id violates packed ABI constraint", (long long)((((DLTensor*)images_spatial_crop_handle)[0].device.device_id)), (long long)((((DLTensor*)images_feature_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_spatial_crop_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_spatial_crop device_type mismatch, expected cuda", (long long)((((DLTensor*)images_spatial_crop_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_img == 0) || !(images_spatial_crop == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_spatial_crop data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_seqlen_downsp_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlen_downsp_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)cu_seqlen_downsp_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen_downsp dtype mismatch, expected int64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_cu_seqlen_downsp_shape)[0]) == (num_img + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen_downsp shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_cu_seqlen_downsp_shape)[0])), (long long)((num_img + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_batch_downsample_cu_seqlen_downsp_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_batch_downsample_cu_seqlen_downsp_strides)[0]);
  }
  if (!(((condval_10 == 1) || (num_img == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen_downsp strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlen_downsp_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen_downsp byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlen_downsp_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlen_downsp_handle)[0].device.device_id) == (((DLTensor*)images_feature_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen_downsp device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_seqlen_downsp_handle)[0].device.device_id)), (long long)((((DLTensor*)images_feature_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlen_downsp_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen_downsp device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlen_downsp_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_img == -1) || !(cu_seqlen_downsp == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen_downsp data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_seqlen_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlen_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)cu_seqlen_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen dtype mismatch, expected int64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_cu_seqlen_shape)[0]) == (num_img + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_cu_seqlen_shape)[0])), (long long)((num_img + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_batch_downsample_cu_seqlen_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_batch_downsample_cu_seqlen_strides)[0]);
  }
  if (!(((condval_11 == 1) || (num_img == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlen_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlen_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlen_handle)[0].device.device_id) == (((DLTensor*)images_feature_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_seqlen_handle)[0].device.device_id)), (long long)((((DLTensor*)images_feature_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlen_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input cu_seqlen device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlen_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_img == -1) || !(cu_seqlen == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input cu_seqlen data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)images_embeds_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)images_embeds_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)images_embeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_images_id_shape)[0]) == ((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_images_id_shape)[0])), (long long)(((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[1]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[1])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[2]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[2])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[3]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds shape[3] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_batch_downsample_images_embeds_shape)[3])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_batch_downsample_images_embeds_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[3]);
  }
  if (!((condval_12 == 1))) {
    int32_t condval_13;
    if ((_batch_downsample_images_embeds_strides == NULL)) {
      condval_13 = 1;
    } else {
      condval_13 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[3]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds strides[3] violates packed ABI constraint", (long long)(condval_13), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_batch_downsample_images_embeds_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[2]);
  }
  if (!((condval_14 == 3))) {
    int32_t condval_15;
    if ((_batch_downsample_images_embeds_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds strides[2] violates packed ABI constraint", (long long)(condval_15), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_batch_downsample_images_embeds_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[1]);
  }
  if (!((condval_16 == 9))) {
    int32_t condval_17;
    if ((_batch_downsample_images_embeds_strides == NULL)) {
      condval_17 = 1;
    } else {
      condval_17 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds strides[1] violates packed ABI constraint", (long long)(condval_17), (long long)(9));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((_batch_downsample_images_embeds_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_strides)[0]);
  }
  if (!(((condval_18 == 9216) || (num_downsampled_patch == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)images_embeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)images_embeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_embeds_handle)[0].device.device_id) == (((DLTensor*)images_feature_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds device_id violates packed ABI constraint", (long long)((((DLTensor*)images_embeds_handle)[0].device.device_id)), (long long)((((DLTensor*)images_feature_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)images_embeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _batch_downsample input images_embeds device_type mismatch, expected cuda", (long long)((((DLTensor*)images_embeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_downsampled_patch == 0) || !(images_embeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds data pointer is NULL");
    return -1;
  }
  uint8_t condval_19;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_19 = (((DLTensor*)images_embeds_sum_handle)[0].dtype.code);
  } else {
    condval_19 = (uint8_t)4;
  }
  uint8_t condval_20;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_20 = (((DLTensor*)images_embeds_sum_handle)[0].dtype.bits);
  } else {
    condval_20 = (uint8_t)16;
  }
  uint16_t condval_21;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_21 = (((DLTensor*)images_embeds_sum_handle)[0].dtype.lanes);
  } else {
    condval_21 = (uint16_t)1;
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || (((condval_19 == (uint8_t)4) && (condval_20 == (uint8_t)16)) && (condval_21 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_22;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_22 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_sum_shape)[0]);
  } else {
    condval_22 = 0;
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || (((int32_t)((int64_t*)_batch_downsample_images_id_shape)[0]) == condval_22)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_23;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_23 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_sum_shape)[1]);
  } else {
    condval_23 = 0;
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || (condval_23 == 1024)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_24;
  if ((_batch_downsample_images_embeds_sum_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_sum_strides)[1]);
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || (condval_24 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_25;
  if ((_batch_downsample_images_embeds_sum_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)_batch_downsample_images_embeds_sum_strides)[0]);
  }
  if (!(((_batch_downsample_images_embeds_sum_is_null || (condval_25 == 1024)) || (num_downsampled_patch == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_26;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_26 = (((DLTensor*)images_embeds_sum_handle)[0].byte_offset);
  } else {
    condval_26 = (uint64_t)0;
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || ((uint64_t)0 == condval_26)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_27;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_27 = (((DLTensor*)images_embeds_sum_handle)[0].device.device_id);
  } else {
    condval_27 = 0;
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || (condval_27 == (((DLTensor*)images_feature_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_28;
  if (!_batch_downsample_images_embeds_sum_is_null) {
    condval_28 = (((DLTensor*)images_embeds_sum_handle)[0].device.device_type);
  } else {
    condval_28 = 0;
  }
  if (!((_batch_downsample_images_embeds_sum_is_null || (condval_28 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_batch_downsample_images_embeds_sum_is_null || (num_downsampled_patch == 0)) || !(images_embeds_sum == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _batch_downsample input images_embeds_sum data pointer is NULL");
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
  if (cu_seqlen == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cu_seqlen;
  if (cu_seqlen_downsp == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = cu_seqlen_downsp;
  if (images_embeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = images_embeds;
  if (images_feature == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = images_feature;
  if (images_id == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = images_id;
  if (images_spatial_crop == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = images_spatial_crop;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_downsampled_patch);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)num_img);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)num_patches);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)num_downsampled_patch);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)256);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = (int64_t)0;
  if (_batch_downsample_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_batch_downsample_kernel", &_batch_downsample_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_batch_downsample_kernel_packed, (TVMFFIAny*) stack_ffi_any, 13, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__batch_downsample(self, args, num_args, result);
}
