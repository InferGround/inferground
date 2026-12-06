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
static void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_reduce_partials_and_rmsnorm_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_reduce_partials_and_rmsnorm_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[11];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "mhc_reduce_partials_and_rmsnorm_fwd_cuda: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_reduce_partials_and_rmsnorm_fwd_cuda: args pointer is NULL");
    return -1;
  }
  int32_t out_mul_splitted_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((out_mul_splitted_type_index == 0) || (out_mul_splitted_type_index == 4)) || (out_mul_splitted_type_index == 7)) || (64 <= out_mul_splitted_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted expected pointer or tensor handle");
    return -1;
  }
  int32_t sqrsum_splitted_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((sqrsum_splitted_type_index == 0) || (sqrsum_splitted_type_index == 4)) || (sqrsum_splitted_type_index == 7)) || (64 <= sqrsum_splitted_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted expected pointer or tensor handle");
    return -1;
  }
  int32_t out_mul_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((out_mul_type_index == 0) || (out_mul_type_index == 4)) || (out_mul_type_index == 7)) || (64 <= out_mul_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul expected pointer or tensor handle");
    return -1;
  }
  int32_t sqrsum_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((sqrsum_type_index == 0) || (sqrsum_type_index == 4)) || (sqrsum_type_index == 7)) || (64 <= sqrsum_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum expected pointer or tensor handle");
    return -1;
  }
  int32_t out_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((out_type_index == 0) || (out_type_index == 4)) || (out_type_index == 7)) || (64 <= out_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out expected pointer or tensor handle");
    return -1;
  }
  void* out_mul_splitted = ((out_mul_splitted_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* sqrsum_splitted = ((sqrsum_splitted_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* out_mul = ((out_mul_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* sqrsum = ((sqrsum_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* out = ((out_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  bool mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_is_null = (out_mul_splitted == NULL);
  if (!(!mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_reduce_partials_and_rmsnorm_fwd_cuda.out_mul_splitted is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_is_null = (sqrsum_splitted == NULL);
  if (!(!mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_reduce_partials_and_rmsnorm_fwd_cuda.sqrsum_splitted is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_is_null = (out_mul == NULL);
  if (!(!mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_reduce_partials_and_rmsnorm_fwd_cuda.out_mul is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_is_null = (sqrsum == NULL);
  if (!(!mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_reduce_partials_and_rmsnorm_fwd_cuda.sqrsum is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_is_null = (out == NULL);
  if (!(!mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_reduce_partials_and_rmsnorm_fwd_cuda.out is expected to have non-NULL pointer");
    return -1;
  }
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape = (((DLTensor*)out_mul_splitted)[0].shape);
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape = (((DLTensor*)sqrsum_splitted)[0].shape);
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape = (((DLTensor*)out_mul)[0].shape);
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_shape = (((DLTensor*)sqrsum)[0].shape);
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_shape = (((DLTensor*)out)[0].shape);
  if (!(((((DLTensor*)out_mul_splitted)[0].ndim) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted ndim mismatch, expected 4", (long long)((((DLTensor*)out_mul_splitted)[0].ndim)), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: mhc_reduce_partials_and_rmsnorm_fwd_cuda.out_mul_splitted, mhc_reduce_partials_and_rmsnorm_fwd_cuda.sqrsum_splitted, mhc_reduce_partials_and_rmsnorm_fwd_cuda.out_mul, mhc_reduce_partials_and_rmsnorm_fwd_cuda.sqrsum, mhc_reduce_partials_and_rmsnorm_fwd_cuda.out");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]);
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides = (((DLTensor*)out_mul_splitted)[0].strides);
  int32_t dev_id = (((DLTensor*)out_mul_splitted)[0].device.device_id);
  void* out_mul_splitted_1 = (((DLTensor*)out_mul_splitted)[0].data);
  if (!(((((DLTensor*)sqrsum_splitted)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted ndim mismatch, expected 3", (long long)((((DLTensor*)sqrsum_splitted)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_strides = (((DLTensor*)sqrsum_splitted)[0].strides);
  void* sqrsum_splitted_1 = (((DLTensor*)sqrsum_splitted)[0].data);
  if (!(((((DLTensor*)out_mul)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul ndim mismatch, expected 3", (long long)((((DLTensor*)out_mul)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides = (((DLTensor*)out_mul)[0].strides);
  void* out_mul_1 = (((DLTensor*)out_mul)[0].data);
  if (!(((((DLTensor*)sqrsum)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum ndim mismatch, expected 2", (long long)((((DLTensor*)sqrsum)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_strides = (((DLTensor*)sqrsum)[0].strides);
  void* sqrsum_1 = (((DLTensor*)sqrsum)[0].data);
  if (!(((((DLTensor*)out)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out ndim mismatch, expected 2", (long long)((((DLTensor*)out)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides = (((DLTensor*)out)[0].strides);
  void* out_1 = (((DLTensor*)out)[0].data);
  if (!(((((((DLTensor*)out_mul_splitted)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)out_mul_splitted)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out_mul_splitted)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[0]) == 16))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[0])), (long long)(16));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[2]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[2])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[3]) == 24))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted shape[3] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[3])), (long long)(24));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides)[3]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides)[3]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted strides[3] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides)[1]);
  }
  if (!(((condval_2 == 24) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_3;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_strides)[0]);
  }
  if (!((((num_tokens * 24) == condval_3) || (num_tokens == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_mul_splitted)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_mul_splitted)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_mul_splitted)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted device_type mismatch, expected cuda", (long long)((((DLTensor*)out_mul_splitted)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(out_mul_splitted_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul_splitted data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sqrsum_splitted)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sqrsum_splitted)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sqrsum_splitted)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape)[0]) == 16))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape)[0])), (long long)(16));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]) == ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1])), (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape)[2]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_shape)[2])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_strides)[1]);
  }
  if (!(((condval_4 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_5;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_splitted_strides)[0]);
  }
  if (!(((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]) == condval_5) || (((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sqrsum_splitted)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sqrsum_splitted)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sqrsum_splitted)[0].device.device_id) == (((DLTensor*)out_mul_splitted)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted device_id violates packed ABI constraint", (long long)((((DLTensor*)sqrsum_splitted)[0].device.device_id)), (long long)((((DLTensor*)out_mul_splitted)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sqrsum_splitted)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted device_type mismatch, expected cuda", (long long)((((DLTensor*)sqrsum_splitted)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(sqrsum_splitted_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum_splitted data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_mul)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)out_mul)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out_mul)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]) == ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1])), (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape)[1]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape)[1])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape)[2]) == 24))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_shape)[2])), (long long)(24));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides)[2]);
  }
  if (!((condval_6 == 1))) {
    int32_t condval_7;
    if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides == NULL)) {
      condval_7 = 1;
    } else {
      condval_7 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul strides[2] violates packed ABI constraint", (long long)(condval_7), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_strides)[0]);
  }
  if (!(((condval_8 == 24) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_mul)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_mul)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_mul)[0].device.device_id) == (((DLTensor*)out_mul_splitted)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul device_id violates packed ABI constraint", (long long)((((DLTensor*)out_mul)[0].device.device_id)), (long long)((((DLTensor*)out_mul_splitted)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_mul)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul device_type mismatch, expected cuda", (long long)((((DLTensor*)out_mul)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(out_mul_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out_mul data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sqrsum)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sqrsum)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sqrsum)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]) == ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1])), (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_shape)[1]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_shape)[1])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_sqrsum_strides)[0]);
  }
  if (!(((condval_9 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sqrsum)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sqrsum)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sqrsum)[0].device.device_id) == (((DLTensor*)out_mul_splitted)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum device_id violates packed ABI constraint", (long long)((((DLTensor*)sqrsum)[0].device.device_id)), (long long)((((DLTensor*)out_mul_splitted)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sqrsum)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum device_type mismatch, expected cuda", (long long)((((DLTensor*)sqrsum)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(sqrsum_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input sqrsum data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)out)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1]) == ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_mul_splitted_shape)[1])), (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_shape)[1]) == 24))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_shape)[1])), (long long)(24));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides)[1]);
  }
  if (!((condval_10 == 1))) {
    int32_t condval_11;
    if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides == NULL)) {
      condval_11 = 1;
    } else {
      condval_11 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out strides[1] violates packed ABI constraint", (long long)(condval_11), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)mhc_reduce_partials_and_rmsnorm_fwd_cuda_out_strides)[0]);
  }
  if (!(((condval_12 == 24) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out)[0].device.device_id) == (((DLTensor*)out_mul_splitted)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out device_id violates packed ABI constraint", (long long)((((DLTensor*)out)[0].device.device_id)), (long long)((((DLTensor*)out_mul_splitted)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out device_type mismatch, expected cuda", (long long)((((DLTensor*)out)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(out_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_reduce_partials_and_rmsnorm_fwd_cuda input out data pointer is NULL");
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
  if (out_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = out_1;
  if (out_mul_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = out_mul_1;
  if (out_mul_splitted_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = out_mul_splitted_1;
  if (sqrsum_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = sqrsum_1;
  if (sqrsum_splitted_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = sqrsum_splitted_1;
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = (int64_t)0;
  if (mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel", &mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 10, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_mhc_reduce_partials_and_rmsnorm_fwd_cuda(self, args, num_args, result);
}
