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

extern "C" __global__ void _norm_kernel(const bfloat16_t* w, const bfloat16_t* x, bfloat16_t* y, int batch, int seqlen, int x_stride_b, int y_stride_b);
extern "C" __global__ void __launch_bounds__(128, 1) _norm_kernel(const bfloat16_t* w, const bfloat16_t* x, bfloat16_t* y, int batch, int seqlen, int x_stride_b, int y_stride_b) {
  int bb = 0;
  int bs = 0;
  bfloat16_t weight_local[16];
  float x_local[32];
  float y_local[32];
  float2 rstd_buf_pack[2];
  float rstd_buf[2];
  extern __shared__ __align__(1024) float workspace[];
  bb = 0;
  bs = ((int)blockIdx.x);
  *(ulonglong4*)(weight_local + 0) = tl::load_global_256(&(*(ulonglong4*)(w + ((((int)threadIdx.x) & 63) * 16))));
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    bfloat16_t x_local_cast[16];
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    ulonglong4 condval;
    if (((((0 <= bs) && ((((bs * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < seqlen)) && (0 <= bb)) && (bb < batch))) {
      condval = tl::load_global_256(&(*(ulonglong4*)(x + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)x_stride_b))))));
    } else {
      condval = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
    }
    *(ulonglong4*)(x_local_cast + 0) = condval;
    for (int vec = 0; vec < 4; ++vec) {
      if ((((bs * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
        float4 __1;
        uint2 v_ = *(uint2*)(x_local_cast + (vec * 4));
        ((float2*)(&__1))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
        ((float2*)(&__1))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
        *(float4*)(x_local + ((i * 16) + (vec * 4))) = __1;
      } else {
        float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
        *(float4*)(x_local + ((i * 16) + (vec * 4))) = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
      }
    }
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    float4 __2;
      float4 v__1 = *(float4*)(x_local + (i_1 * 4));
      *(float2*)(&(__2.x)) = tl::mul2(*(float2*)(&(v__1.x)), *(float2*)(&(v__1.x)));
      *(float2*)(&(__2.z)) = tl::mul2(*(float2*)(&(v__1.z)), *(float2*)(&(v__1.z)));
    *(float4*)(y_local + (i_1 * 4)) = __2;
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    float broadcast_var_2 = 0x0p+0f/*0.000000e+00*/;
    rstd_buf_pack[i_2] = make_float2(broadcast_var_2, broadcast_var_2);
    #pragma unroll
    for (int rv = 0; rv < 8; ++rv) {
      rstd_buf_pack[i_2] = tl::add2(rstd_buf_pack[i_2], *(float2*)(y_local + ((i_2 * 16) + (rv * 2))));
    }
    rstd_buf[i_2] = ((rstd_buf_pack[i_2]).x + (rstd_buf_pack[i_2]).y);
    __syncthreads();
    rstd_buf[i_2] = tl::AllReduce<tl::SumOp, 64, 1, 0, tl::NamedBarrier<128>>::run(rstd_buf[i_2], (&(workspace[0])));
  }
  #pragma unroll
  for (int i_3 = 0; i_3 < 2; ++i_3) {
    rstd_buf[i_3] = rsqrtf(((rstd_buf[i_3] / 0x1p+10f/*1.024000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 8; ++i_4) {
    float4 __3;
      float4 __4;
        float4 v__2 = *(float4*)(x_local + (i_4 * 4));
        float4 v__3 = make_float4(rstd_buf[(i_4 >> 2)], rstd_buf[(i_4 >> 2)], rstd_buf[(i_4 >> 2)], rstd_buf[(i_4 >> 2)]);
        *(float2*)(&(__4.x)) = tl::mul2(*(float2*)(&(v__2.x)), *(float2*)(&(v__3.x)));
        *(float2*)(&(__4.z)) = tl::mul2(*(float2*)(&(v__2.z)), *(float2*)(&(v__3.z)));
      float4 __5;
      uint2 v__4 = *(uint2*)(weight_local + ((i_4 & 3) * 4));
      ((float2*)(&__5))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__4))[0]);
      ((float2*)(&__5))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__4))[1]);
      *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(__4.x)), *(float2*)(&(__5.x)));
      *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(__4.z)), *(float2*)(&(__5.z)));
    *(float4*)(y_local + (i_4 * 4)) = __3;
  }
  cudaTriggerProgrammaticLaunchCompletion();
  #pragma unroll
  for (int i_5 = 0; i_5 < 2; ++i_5) {
    bfloat16_t y_local_cast_1[16];
    if ((((bs * 4) + (i_5 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
      for (int vec_1 = 0; vec_1 < 4; ++vec_1) {
        uint2 __6;
        float4 v__5 = *(float4*)(y_local + ((i_5 * 16) + (vec_1 * 4)));
        (reinterpret_cast<__nv_bfloat162*>(&__6))[0] = __float22bfloat162_rn(((float2*)(&v__5))[0]);
        (reinterpret_cast<__nv_bfloat162*>(&__6))[1] = __float22bfloat162_rn(((float2*)(&v__5))[1]);
        *(uint2*)(y_local_cast_1 + (vec_1 * 4)) = __6;
      }
    }
    if ((((bs * 4) + (i_5 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
      if (0 <= bs) {
        if ((((bs * 4) + (i_5 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
          if (0 <= bb) {
            if (bb < batch) {
              tl::store_global_256(&(*(ulonglong4*)(y + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_5) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)y_stride_b))))), *(ulonglong4*)(y_local_cast_1 + 0));
            }
          }
        }
      }
    }
  }
}

