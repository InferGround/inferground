#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void mhc_pre_apply_mix_fwd_cuda_kernel(const float* __restrict__ mix, bfloat16_t* __restrict__ o, const bfloat16_t* __restrict__ x, int n);
extern "C" __global__ void __launch_bounds__(64, 1) mhc_pre_apply_mix_fwd_cuda_kernel(const float* __restrict__ mix, bfloat16_t* __restrict__ o, const bfloat16_t* __restrict__ x, int n) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* os = ((void*)((char*)buf_dyn_shmem + 0));
  void* xs = ((void*)((char*)buf_dyn_shmem + 0));
  float mixl[4];
  float xl[64];
  float ol[16];
  *(float4*)(mixl + 0) = *(float4*)(mix + ((((int64_t)((int)blockIdx.x)) / (int64_t)5) * (int64_t)4));
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    *(uint4*)(((bfloat16_t*)xs) + ((i * 512) + (((int)threadIdx.x) * 8))) = *(uint4*)(x + ((((((((int64_t)((int)blockIdx.x)) / (int64_t)5) * (int64_t)20480) + ((((int64_t)i) >> (int64_t)1) * (int64_t)5120)) + ((((int64_t)((int)blockIdx.x)) % (int64_t)5) * (int64_t)1024)) + ((((int64_t)i) & (int64_t)1) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)));
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    bfloat16_t xs_local_cast[8];
    *(uint4*)(xs_local_cast + 0) = *(uint4*)(((bfloat16_t*)xs) + ((i_1 * 512) + (((int)threadIdx.x) * 8)));
    for (int vec = 0; vec < 2; ++vec) {
      float4 __1;
      uint2 v_ = *(uint2*)(xs_local_cast + (vec * 4));
      ((float2*)(&__1))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
      ((float2*)(&__1))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
      *(float4*)(xl + ((i_1 * 8) + (vec * 4))) = __1;
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 4; ++i_2) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(ol + (i_2 * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int i_mhc = 0; i_mhc < 4; ++i_mhc) {
    #pragma unroll
    for (int i_3 = 0; i_3 < 4; ++i_3) {
      float4 __2;
        float4 v__1 = make_float4(mixl[i_mhc], mixl[i_mhc], mixl[i_mhc], mixl[i_mhc]);
        float4 v__2 = *(float4*)(xl + ((i_mhc * 16) + (i_3 * 4)));
        float4 v__3 = *(float4*)(ol + (i_3 * 4));
        *(float2*)(&(__2.x)) = tl::fma2(*(float2*)(&(v__1.x)), *(float2*)(&(v__2.x)), *(float2*)(&(v__3.x)));
        *(float2*)(&(__2.z)) = tl::fma2(*(float2*)(&(v__1.z)), *(float2*)(&(v__2.z)), *(float2*)(&(v__3.z)));
      *(float4*)(ol + (i_3 * 4)) = __2;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i_4 = 0; i_4 < 2; ++i_4) {
    bfloat16_t os_local_cast_1[8];
    for (int vec_1 = 0; vec_1 < 2; ++vec_1) {
      uint2 __3;
      float4 v__4 = *(float4*)(ol + ((i_4 * 8) + (vec_1 * 4)));
      (reinterpret_cast<__nv_bfloat162*>(&__3))[0] = __float22bfloat162_rn(((float2*)(&v__4))[0]);
      (reinterpret_cast<__nv_bfloat162*>(&__3))[1] = __float22bfloat162_rn(((float2*)(&v__4))[1]);
      *(uint2*)(os_local_cast_1 + (vec_1 * 4)) = __3;
    }
    *(uint4*)(((bfloat16_t*)os) + ((i_4 * 512) + (((int)threadIdx.x) * 8))) = *(uint4*)(os_local_cast_1 + 0);
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 2; ++i_5) {
    *(uint4*)(o + (((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + (((int64_t)i_5) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))) = *(uint4*)(((bfloat16_t*)os) + ((i_5 * 512) + (((int)threadIdx.x) * 8)));
  }
}

