#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _fused_norm_rope_hadamard_cast_store_kvcache_kernel(bfloat16_t* out_bf16, const bfloat16_t* weight, const bfloat16_t* x, int n, int x_stride_n);
extern "C" __global__ void __launch_bounds__(128, 1) _fused_norm_rope_hadamard_cast_store_kvcache_kernel(bfloat16_t* out_bf16, const bfloat16_t* weight, const bfloat16_t* x, int n, int x_stride_n) {
  bfloat16_t x_bf16_local[16];
  bfloat16_t weight_local[16];
  float partial = 0x0p+0f/*0.000000e+00*/;
  float x_fp32_local[16];
  float norm_sq_local[16];
  float partial_local[2];
  float rstd_local[1];
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 16) + (((int)threadIdx.x) >> 3)) < n) {
    *(ulonglong4*)(x_bf16_local + 0) = tl::load_global_256(&(*(ulonglong4*)(x + (((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)16) + (((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)((int)threadIdx.x)) >> (int64_t)3)) * ((int64_t)x_stride_n))))));
  } else {
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    *(ulonglong4*)(x_bf16_local + 0) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
  }
  *(ulonglong4*)(weight_local + 0) = tl::load_global_256(&(*(ulonglong4*)(weight + ((((int)threadIdx.x) & 7) * 16))));
  partial = 0x0p+0f/*0.000000e+00*/;
  for (int k = 0; k < 4; ++k) {
    float4 __1;
    uint2 v_ = *(uint2*)(x_bf16_local + (k * 4));
    ((float2*)(&__1))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
    ((float2*)(&__1))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
    *(float4*)(x_fp32_local + (k * 4)) = __1;
  }
  #pragma unroll
  for (int k_1 = 0; k_1 < 16; ++k_1) {
    norm_sq_local[k_1] = (x_fp32_local[k_1] * x_fp32_local[k_1]);
  }
  float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
  *(float2*)(partial_local + 0) = make_float2(broadcast_var_1, broadcast_var_1);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    partial_local[0] = (partial_local[0] + norm_sq_local[(i * 2)]);
    partial_local[1] = (partial_local[1] + norm_sq_local[((i * 2) + 1)]);
  }
  partial = (partial_local[0] + partial_local[1]);
  #pragma unroll
  for (int r = 0; r < 3; ++r) {
    partial = (partial + __shfl_xor_sync((uint)4294967295, partial, (1 << (2 - r)), 32));
  }
  rstd_local[0] = partial;
  rstd_local[0] = rsqrtf(((rstd_local[0] / 0x1p+7f/*1.280000e+02*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  for (int k_2 = 0; k_2 < 4; ++k_2) {
    float4 __2;
      float4 __3;
        float4 v__1 = *(float4*)(x_fp32_local + (k_2 * 4));
        float4 v__2 = make_float4(rstd_local[0], rstd_local[0], rstd_local[0], rstd_local[0]);
        *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__1.x)), *(float2*)(&(v__2.x)));
        *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__1.z)), *(float2*)(&(v__2.z)));
      float4 __4;
      uint2 v__3 = *(uint2*)(weight_local + (k_2 * 4));
      ((float2*)(&__4))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__3))[0]);
      ((float2*)(&__4))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__3))[1]);
      *(float2*)(&(__2.x)) = tl::mul2(*(float2*)(&(__3.x)), *(float2*)(&(__4.x)));
      *(float2*)(&(__2.z)) = tl::mul2(*(float2*)(&(__3.z)), *(float2*)(&(__4.z)));
    *(float4*)(x_fp32_local + (k_2 * 4)) = __2;
    uint2 __5;
    float4 v__4 = *(float4*)(x_fp32_local + (k_2 * 4));
    (reinterpret_cast<__nv_bfloat162*>(&__5))[0] = __float22bfloat162_rn(((float2*)(&v__4))[0]);
    (reinterpret_cast<__nv_bfloat162*>(&__5))[1] = __float22bfloat162_rn(((float2*)(&v__4))[1]);
    *(uint2*)(x_bf16_local + (k_2 * 4)) = __5;
  }
  cudaTriggerProgrammaticLaunchCompletion();
  if (((((int)blockIdx.x) * 16) + (((int)threadIdx.x) >> 3)) < n) {
    tl::store_global_256(&(*(ulonglong4*)(out_bf16 + ((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)))), *(ulonglong4*)(x_bf16_local + 0));
  }
}

