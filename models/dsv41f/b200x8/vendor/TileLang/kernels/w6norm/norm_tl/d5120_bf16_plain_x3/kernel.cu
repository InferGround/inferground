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

extern "C" __global__ void _norm_kernel(const bfloat16_t* w, const bfloat16_t* x, bfloat16_t* y, int batch, int seqlen, int x_stride_b, int y_stride_b);
extern "C" __global__ void __launch_bounds__(128, 1) _norm_kernel(const bfloat16_t* w, const bfloat16_t* x, bfloat16_t* y, int batch, int seqlen, int x_stride_b, int y_stride_b) {
  int bb = 0;
  int bs = 0;
  bfloat16_t weight_local[40];
  float x_local[40];
  float y_local[40];
  float rstd_buf[1];
  extern __shared__ __align__(1024) float workspace[];
  int rmod = (((int)blockIdx.x) % seqlen);
  int rdiv = (((int)blockIdx.x) / seqlen);
  bb = ((((0 <= seqlen) && (0 <= rmod)) || ((seqlen < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
  int rmod_1 = (((int)blockIdx.x) % seqlen);
  bs = ((((0 <= seqlen) && (0 <= rmod_1)) || ((seqlen < 0) && (rmod_1 <= 0))) ? rmod_1 : (rmod_1 + seqlen));
  #pragma unroll
  for (int i = 0; i < 5; ++i) {
    *(uint4*)(weight_local + (i * 8)) = *(uint4*)(w + ((i * 1024) + (((int)threadIdx.x) * 8)));
  }
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i_1 = 0; i_1 < 5; ++i_1) {
    bfloat16_t x_local_cast[8];
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    uint4 condval;
    if (((((0 <= bs) && (bs < seqlen)) && (0 <= bb)) && (bb < batch))) {
      condval = *(uint4*)(x + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_1) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)x_stride_b))));
    } else {
      condval = make_uint4(__pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var));
    }
    *(uint4*)(x_local_cast + 0) = condval;
    for (int vec = 0; vec < 2; ++vec) {
      if (bs < seqlen) {
        float4 __1;
        uint2 v_ = *(uint2*)(x_local_cast + (vec * 4));
        ((float2*)(&__1))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
        ((float2*)(&__1))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
        *(float4*)(x_local + ((i_1 * 8) + (vec * 4))) = __1;
      } else {
        float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
        *(float4*)(x_local + ((i_1 * 8) + (vec * 4))) = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
      }
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 10; ++i_2) {
    float4 __2;
      float4 v__1 = *(float4*)(x_local + (i_2 * 4));
      *(float2*)(&(__2.x)) = tl::mul2(*(float2*)(&(v__1.x)), *(float2*)(&(v__1.x)));
      *(float2*)(&(__2.z)) = tl::mul2(*(float2*)(&(v__1.z)), *(float2*)(&(v__1.z)));
    *(float4*)(y_local + (i_2 * 4)) = __2;
  }
  rstd_buf[0] = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int rv = 0; rv < 40; ++rv) {
    rstd_buf[0] = (rstd_buf[0] + y_local[(((rv % 5) * 8) + (rv / 5))]);
  }
  rstd_buf[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(rstd_buf[0], (&(workspace[0])));
  rstd_buf[0] = rsqrtf(((rstd_buf[0] / 0x1.4p+12f/*5.120000e+03*/) + 0x1.79ca10c924223p-67f/*1.000000e-20*/));
  #pragma unroll
  for (int i_3 = 0; i_3 < 10; ++i_3) {
    float4 __3;
      float4 __4;
        float4 v__2 = *(float4*)(x_local + (i_3 * 4));
        float4 v__3 = make_float4(rstd_buf[0], rstd_buf[0], rstd_buf[0], rstd_buf[0]);
        *(float2*)(&(__4.x)) = tl::mul2(*(float2*)(&(v__2.x)), *(float2*)(&(v__3.x)));
        *(float2*)(&(__4.z)) = tl::mul2(*(float2*)(&(v__2.z)), *(float2*)(&(v__3.z)));
      float4 __5;
      uint2 v__4 = *(uint2*)(weight_local + (i_3 * 4));
      ((float2*)(&__5))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__4))[0]);
      ((float2*)(&__5))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__4))[1]);
      *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(__4.x)), *(float2*)(&(__5.x)));
      *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(__4.z)), *(float2*)(&(__5.z)));
    *(float4*)(y_local + (i_3 * 4)) = __3;
  }
  cudaTriggerProgrammaticLaunchCompletion();
  #pragma unroll
  for (int i_4 = 0; i_4 < 5; ++i_4) {
    bfloat16_t y_local_cast_1[8];
    if (bs < seqlen) {
      for (int vec_1 = 0; vec_1 < 2; ++vec_1) {
        uint2 __6;
        float4 v__5 = *(float4*)(y_local + ((i_4 * 8) + (vec_1 * 4)));
        (reinterpret_cast<__nv_bfloat162*>(&__6))[0] = __float22bfloat162_rn(((float2*)(&v__5))[0]);
        (reinterpret_cast<__nv_bfloat162*>(&__6))[1] = __float22bfloat162_rn(((float2*)(&v__5))[1]);
        *(uint2*)(y_local_cast_1 + (vec_1 * 4)) = __6;
      }
    }
    if (bs < seqlen) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            *(uint4*)(y + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_4) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)y_stride_b)))) = *(uint4*)(y_local_cast_1 + 0);
          }
        }
      }
    }
  }
}

