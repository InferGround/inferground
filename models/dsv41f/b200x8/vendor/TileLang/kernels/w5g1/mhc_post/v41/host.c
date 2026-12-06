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
static void* mhc_post_fwd_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_post_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_post_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "mhc_post_fwd_cuda: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_post_fwd_cuda: args pointer is NULL");
    return -1;
  }
  int32_t a_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((a_type_index == 0) || (a_type_index == 4)) || (a_type_index == 7)) || (64 <= a_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input a expected pointer or tensor handle");
    return -1;
  }
  int32_t b_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((b_type_index == 0) || (b_type_index == 4)) || (b_type_index == 7)) || (64 <= b_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input b expected pointer or tensor handle");
    return -1;
  }
  int32_t c_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((c_type_index == 0) || (c_type_index == 4)) || (c_type_index == 7)) || (64 <= c_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input c expected pointer or tensor handle");
    return -1;
  }
  int32_t d_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((d_type_index == 0) || (d_type_index == 4)) || (d_type_index == 7)) || (64 <= d_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input d expected pointer or tensor handle");
    return -1;
  }
  int32_t x_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((x_type_index == 0) || (x_type_index == 4)) || (x_type_index == 7)) || (64 <= x_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input x expected pointer or tensor handle");
    return -1;
  }
  void* a = ((a_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* b = ((b_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* c = ((c_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* d = ((d_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* x = ((x_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  bool mhc_post_fwd_cuda_a_is_null = (a == NULL);
  if (!(!mhc_post_fwd_cuda_a_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_post_fwd_cuda.a is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_post_fwd_cuda_b_is_null = (b == NULL);
  if (!(!mhc_post_fwd_cuda_b_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_post_fwd_cuda.b is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_post_fwd_cuda_c_is_null = (c == NULL);
  if (!(!mhc_post_fwd_cuda_c_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_post_fwd_cuda.c is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_post_fwd_cuda_d_is_null = (d == NULL);
  if (!(!mhc_post_fwd_cuda_d_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_post_fwd_cuda.d is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_post_fwd_cuda_x_is_null = (x == NULL);
  if (!(!mhc_post_fwd_cuda_x_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_post_fwd_cuda.x is expected to have non-NULL pointer");
    return -1;
  }
  void* mhc_post_fwd_cuda_a_shape = (((DLTensor*)a)[0].shape);
  void* mhc_post_fwd_cuda_b_shape = (((DLTensor*)b)[0].shape);
  void* mhc_post_fwd_cuda_c_shape = (((DLTensor*)c)[0].shape);
  void* mhc_post_fwd_cuda_d_shape = (((DLTensor*)d)[0].shape);
  void* mhc_post_fwd_cuda_x_shape = (((DLTensor*)x)[0].shape);
  if (!(((((DLTensor*)a)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a ndim mismatch, expected 3", (long long)((((DLTensor*)a)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n requires at least one non-null buffer among: mhc_post_fwd_cuda.a, mhc_post_fwd_cuda.b, mhc_post_fwd_cuda.c, mhc_post_fwd_cuda.d, mhc_post_fwd_cuda.x");
    return -1;
  }
  int32_t n = ((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0]);
  void* mhc_post_fwd_cuda_a_strides = (((DLTensor*)a)[0].strides);
  int32_t dev_id = (((DLTensor*)a)[0].device.device_id);
  void* a_1 = (((DLTensor*)a)[0].data);
  if (!(((((DLTensor*)b)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b ndim mismatch, expected 3", (long long)((((DLTensor*)b)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_post_fwd_cuda_b_strides = (((DLTensor*)b)[0].strides);
  void* b_1 = (((DLTensor*)b)[0].data);
  if (!(((((DLTensor*)c)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c ndim mismatch, expected 2", (long long)((((DLTensor*)c)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_post_fwd_cuda_c_strides = (((DLTensor*)c)[0].strides);
  void* c_1 = (((DLTensor*)c)[0].data);
  if (!(((((DLTensor*)d)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d ndim mismatch, expected 2", (long long)((((DLTensor*)d)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_post_fwd_cuda_d_strides = (((DLTensor*)d)[0].strides);
  void* d_1 = (((DLTensor*)d)[0].data);
  if (!(((((DLTensor*)x)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x ndim mismatch, expected 3", (long long)((((DLTensor*)x)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_post_fwd_cuda_x_strides = (((DLTensor*)x)[0].strides);
  void* x_1 = (((DLTensor*)x)[0].data);
  if (!(((((((DLTensor*)a)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)a)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)a)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input a dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[2]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[2])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((mhc_post_fwd_cuda_a_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)mhc_post_fwd_cuda_a_strides)[2]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((mhc_post_fwd_cuda_a_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_a_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a strides[2] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((mhc_post_fwd_cuda_a_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_a_strides)[1]);
  }
  if (!((condval_2 == 4))) {
    int32_t condval_3;
    if ((mhc_post_fwd_cuda_a_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_a_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((mhc_post_fwd_cuda_a_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_a_strides)[0]);
  }
  if (!(((condval_4 == 16) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input a strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)a)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)a)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)a)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input a device_type mismatch, expected cuda", (long long)((((DLTensor*)a)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(a_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input a data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)b)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)b)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)b)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input b dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0]) == ((int32_t)((int64_t*)mhc_post_fwd_cuda_b_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_b_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_b_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_b_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_b_shape)[2]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_b_shape)[2])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((mhc_post_fwd_cuda_b_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_b_strides)[2]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((mhc_post_fwd_cuda_b_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_b_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b strides[2] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((mhc_post_fwd_cuda_b_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_b_strides)[1]);
  }
  if (!((condval_7 == 5120))) {
    int32_t condval_8;
    if ((mhc_post_fwd_cuda_b_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_b_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((mhc_post_fwd_cuda_b_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_b_strides)[0]);
  }
  if (!(((condval_9 == 20480) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input b strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)b)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)b)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)b)[0].device.device_id) == (((DLTensor*)a)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b device_id violates packed ABI constraint", (long long)((((DLTensor*)b)[0].device.device_id)), (long long)((((DLTensor*)a)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)b)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input b device_type mismatch, expected cuda", (long long)((((DLTensor*)b)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(b_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input b data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)c)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)c)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)c)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input c dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0]) == ((int32_t)((int64_t*)mhc_post_fwd_cuda_c_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_c_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_c_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_c_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((mhc_post_fwd_cuda_c_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_c_strides)[1]);
  }
  if (!((condval_10 == 1))) {
    int32_t condval_11;
    if ((mhc_post_fwd_cuda_c_strides == NULL)) {
      condval_11 = 1;
    } else {
      condval_11 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_c_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c strides[1] violates packed ABI constraint", (long long)(condval_11), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((mhc_post_fwd_cuda_c_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_c_strides)[0]);
  }
  if (!(((condval_12 == 4) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input c strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)c)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)c)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)c)[0].device.device_id) == (((DLTensor*)a)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c device_id violates packed ABI constraint", (long long)((((DLTensor*)c)[0].device.device_id)), (long long)((((DLTensor*)a)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)c)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input c device_type mismatch, expected cuda", (long long)((((DLTensor*)c)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(c_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input c data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)d)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)d)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)d)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input d dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0]) == ((int32_t)((int64_t*)mhc_post_fwd_cuda_d_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_d_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_d_shape)[1]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_d_shape)[1])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((mhc_post_fwd_cuda_d_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_d_strides)[1]);
  }
  if (!((condval_13 == 1))) {
    int32_t condval_14;
    if ((mhc_post_fwd_cuda_d_strides == NULL)) {
      condval_14 = 1;
    } else {
      condval_14 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_d_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d strides[1] violates packed ABI constraint", (long long)(condval_14), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((mhc_post_fwd_cuda_d_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_d_strides)[0]);
  }
  if (!(((condval_15 == 5120) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input d strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)d)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)d)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)d)[0].device.device_id) == (((DLTensor*)a)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d device_id violates packed ABI constraint", (long long)((((DLTensor*)d)[0].device.device_id)), (long long)((((DLTensor*)a)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)d)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input d device_type mismatch, expected cuda", (long long)((((DLTensor*)d)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(d_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input d data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)x)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input x dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0]) == ((int32_t)((int64_t*)mhc_post_fwd_cuda_x_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_a_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_x_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_x_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_x_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_post_fwd_cuda_x_shape)[2]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_post_fwd_cuda_x_shape)[2])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((mhc_post_fwd_cuda_x_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_x_strides)[2]);
  }
  if (!((condval_16 == 1))) {
    int32_t condval_17;
    if ((mhc_post_fwd_cuda_x_strides == NULL)) {
      condval_17 = 1;
    } else {
      condval_17 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_x_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x strides[2] violates packed ABI constraint", (long long)(condval_17), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((mhc_post_fwd_cuda_x_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_x_strides)[1]);
  }
  if (!((condval_18 == 5120))) {
    int32_t condval_19;
    if ((mhc_post_fwd_cuda_x_strides == NULL)) {
      condval_19 = 1;
    } else {
      condval_19 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_x_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x strides[1] violates packed ABI constraint", (long long)(condval_19), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((mhc_post_fwd_cuda_x_strides == NULL)) {
    condval_20 = 1;
  } else {
    condval_20 = ((int32_t)((int64_t*)mhc_post_fwd_cuda_x_strides)[0]);
  }
  if (!(((condval_20 == 20480) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input x strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x)[0].device.device_id) == (((DLTensor*)a)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x device_id violates packed ABI constraint", (long long)((((DLTensor*)x)[0].device.device_id)), (long long)((((DLTensor*)a)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_post_fwd_cuda input x device_type mismatch, expected cuda", (long long)((((DLTensor*)x)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(x_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_post_fwd_cuda input x data pointer is NULL");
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
  if (a_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = a_1;
  if (b_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = b_1;
  if (c_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = c_1;
  if (d_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = d_1;
  if (x_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = x_1;
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)20480);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (mhc_post_fwd_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "mhc_post_fwd_cuda_kernel", &mhc_post_fwd_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(mhc_post_fwd_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_mhc_post_fwd_cuda(self, args, num_args, result);
}
