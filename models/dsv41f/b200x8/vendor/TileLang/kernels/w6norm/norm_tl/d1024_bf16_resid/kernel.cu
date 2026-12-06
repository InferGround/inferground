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

extern "C" __global__ void _norm_kernel(const bfloat16_t* residual, bfloat16_t* residual_out, const bfloat16_t* w, const bfloat16_t* x, bfloat16_t* y, int batch, int residual_out_stride_b, int residual_stride_b, int seqlen, int x_stride_b, int y_stride_b);
extern "C" __global__ void __launch_bounds__(128, 1) _norm_kernel(const bfloat16_t* residual, bfloat16_t* residual_out, const bfloat16_t* w, const bfloat16_t* x, bfloat16_t* y, int batch, int residual_out_stride_b, int residual_stride_b, int seqlen, int x_stride_b, int y_stride_b) {
  int bb = 0;
  int bs = 0;
  bfloat16_t weight_local[16];
  bfloat16_t x_input_local[32];
  bfloat16_t residual_local[32];
  float x_local[32];
  float y_local[32];
  float2 rstd_buf_pack[2];
  float rstd_buf[2];
  extern __shared__ __align__(1024) float workspace[];
  int rmod = (((int)blockIdx.x) % ((seqlen + 3) >> 2));
  int rdiv = (((int)blockIdx.x) / ((seqlen + 3) >> 2));
  bb = ((((0 <= ((seqlen + 3) >> 2)) && (0 <= rmod)) || ((((seqlen + 3) >> 2) < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
  int rmod_1 = (((int)blockIdx.x) % ((seqlen + 3) >> 2));
  bs = ((((0 <= ((seqlen + 3) >> 2)) && (0 <= rmod_1)) || ((((seqlen + 3) >> 2) < 0) && (rmod_1 <= 0))) ? rmod_1 : (rmod_1 + ((seqlen + 3) >> 2)));
  *(ulonglong4*)(weight_local + 0) = tl::load_global_256(&(*(ulonglong4*)(w + ((((int)threadIdx.x) & 63) * 16))));
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if ((((bs * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      ulonglong4 condval;
      if (((((0 <= bs) && ((((bs * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < seqlen)) && (0 <= bb)) && (bb < batch))) {
        condval = tl::load_global_256(&(*(ulonglong4*)(x + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)x_stride_b))))));
      } else {
        condval = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(x_input_local + (i * 16)) = condval;
      bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      ulonglong4 condval_1;
      if (((((0 <= bs) && ((((bs * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < seqlen)) && (0 <= bb)) && (bb < batch))) {
        condval_1 = tl::load_global_256(&(*(ulonglong4*)(residual + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)residual_stride_b))))));
      } else {
        condval_1 = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1), tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1), tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1), tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1));
      }
      *(ulonglong4*)(residual_local + (i * 16)) = condval_1;
    } else {
      bfloat16_t broadcast_var_2 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(ulonglong4*)(x_input_local + (i * 16)) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2), tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2), tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2), tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2));
      bfloat16_t broadcast_var_3 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(ulonglong4*)(residual_local + (i * 16)) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3), tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3), tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3), tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3));
    }
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    uint2 __1;
      uint2 v_ = *(uint2*)(x_input_local + (i_1 * 4));
      uint2 v__1 = *(uint2*)(residual_local + (i_1 * 4));
      *(uint1*)(&(__1.x)) = tl::to_uint1(tl::add2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v_.x))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__1.x)))));
      *(uint1*)(&(__1.y)) = tl::to_uint1(tl::add2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v_.y))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__1.y)))));
    *(uint2*)(x_input_local + (i_1 * 4)) = __1;
    float4 __2;
    uint2 v__2 = *(uint2*)(x_input_local + (i_1 * 4));
    ((float2*)(&__2))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__2))[0]);
    ((float2*)(&__2))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__2))[1]);
    *(float4*)(x_local + (i_1 * 4)) = __2;
  }
  if (0 <= bs) {
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      if ((((bs * 4) + (i_2 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
        if ((((bs * 4) + (i_2 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
          if (0 <= bb) {
            if (bb < batch) {
              tl::store_global_256(&(*(ulonglong4*)(residual_out + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_2) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)residual_out_stride_b))))), *(ulonglong4*)(x_input_local + (i_2 * 16)));
            }
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_3 = 0; i_3 < 8; ++i_3) {
    float4 __3;
      float4 v__3 = *(float4*)(x_local + (i_3 * 4));
      *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__3.x)), *(float2*)(&(v__3.x)));
      *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__3.z)), *(float2*)(&(v__3.z)));
    *(float4*)(y_local + (i_3 * 4)) = __3;
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 2; ++i_4) {
    float broadcast_var_4 = 0x0p+0f/*0.000000e+00*/;
    rstd_buf_pack[i_4] = make_float2(broadcast_var_4, broadcast_var_4);
    #pragma unroll
    for (int rv = 0; rv < 8; ++rv) {
      rstd_buf_pack[i_4] = tl::add2(rstd_buf_pack[i_4], *(float2*)(y_local + ((i_4 * 16) + (rv * 2))));
    }
    rstd_buf[i_4] = ((rstd_buf_pack[i_4]).x + (rstd_buf_pack[i_4]).y);
    __syncthreads();
    rstd_buf[i_4] = tl::AllReduce<tl::SumOp, 64, 1, 0, tl::NamedBarrier<128>>::run(rstd_buf[i_4], (&(workspace[0])));
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 2; ++i_5) {
    rstd_buf[i_5] = rsqrtf(((rstd_buf[i_5] / 0x1p+10f/*1.024000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  }
  #pragma unroll
  for (int i_6 = 0; i_6 < 8; ++i_6) {
    float4 __4;
      float4 __5;
        float4 v__4 = *(float4*)(x_local + (i_6 * 4));
        float4 v__5 = make_float4(rstd_buf[(i_6 >> 2)], rstd_buf[(i_6 >> 2)], rstd_buf[(i_6 >> 2)], rstd_buf[(i_6 >> 2)]);
        *(float2*)(&(__5.x)) = tl::mul2(*(float2*)(&(v__4.x)), *(float2*)(&(v__5.x)));
        *(float2*)(&(__5.z)) = tl::mul2(*(float2*)(&(v__4.z)), *(float2*)(&(v__5.z)));
      float4 __6;
      uint2 v__6 = *(uint2*)(weight_local + ((i_6 & 3) * 4));
      ((float2*)(&__6))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__6))[0]);
      ((float2*)(&__6))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__6))[1]);
      *(float2*)(&(__4.x)) = tl::mul2(*(float2*)(&(__5.x)), *(float2*)(&(__6.x)));
      *(float2*)(&(__4.z)) = tl::mul2(*(float2*)(&(__5.z)), *(float2*)(&(__6.z)));
    *(float4*)(y_local + (i_6 * 4)) = __4;
  }
  cudaTriggerProgrammaticLaunchCompletion();
  #pragma unroll
  for (int i_7 = 0; i_7 < 2; ++i_7) {
    bfloat16_t y_local_cast[16];
    if ((((bs * 4) + (i_7 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
      for (int vec = 0; vec < 4; ++vec) {
        uint2 __7;
        float4 v__7 = *(float4*)(y_local + ((i_7 * 16) + (vec * 4)));
        (reinterpret_cast<__nv_bfloat162*>(&__7))[0] = __float22bfloat162_rn(((float2*)(&v__7))[0]);
        (reinterpret_cast<__nv_bfloat162*>(&__7))[1] = __float22bfloat162_rn(((float2*)(&v__7))[1]);
        *(uint2*)(y_local_cast + (vec * 4)) = __7;
      }
    }
    if ((((bs * 4) + (i_7 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
      if (0 <= bs) {
        if ((((bs * 4) + (i_7 * 2)) + (((int)threadIdx.x) >> 6)) < seqlen) {
          if (0 <= bb) {
            if (bb < batch) {
              tl::store_global_256(&(*(ulonglong4*)(y + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_7) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)y_stride_b))))), *(ulonglong4*)(y_local_cast + 0));
            }
          }
        }
      }
    }
  }
}

