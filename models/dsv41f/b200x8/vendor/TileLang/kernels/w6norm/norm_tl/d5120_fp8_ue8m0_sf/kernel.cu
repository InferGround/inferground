#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _norm_kernel(const bfloat16_t* residual, bfloat16_t* residual_out, uchar* sf, const bfloat16_t* w, const bfloat16_t* x, fp8_e4_t* y, bfloat16_t* y_origin, int batch, int residual_out_stride_b, int residual_stride_b, int seqlen, int x_stride_b, int y_origin_stride_b, int y_stride_b);
extern "C" __global__ void __launch_bounds__(128, 1) _norm_kernel(const bfloat16_t* residual, bfloat16_t* residual_out, uchar* sf, const bfloat16_t* w, const bfloat16_t* x, fp8_e4_t* y, bfloat16_t* y_origin, int batch, int residual_out_stride_b, int residual_stride_b, int seqlen, int x_stride_b, int y_origin_stride_b, int y_stride_b) {
  int bb = 0;
  int bs = 0;
  bfloat16_t weight_local[40];
  bfloat16_t x_input_local[40];
  bfloat16_t residual_local[40];
  float x_local[40];
  float y_local[40];
  float rstd_buf[1];
  extern __shared__ __align__(1024) float workspace[];
  float y_q_reshaped[40];
  float2 amax_cast_local_pack[5];
  float amax_cast_local[5];
  float scale_local[5];
  uchar sf_uint8_local[5];
  fp8_e4_t y_fp8_local[40];
  bb = 0;
  bs = ((int)blockIdx.x);
  #pragma unroll
  for (int i = 0; i < 5; ++i) {
    *(uint4*)(weight_local + (i * 8)) = *(uint4*)(w + ((i * 1024) + (((int)threadIdx.x) * 8)));
  }
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i_1 = 0; i_1 < 5; ++i_1) {
    if (bs < seqlen) {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      uint4 condval;
      if ((((0 <= bs) && (0 <= bb)) && (bb < batch))) {
        condval = *(uint4*)(x + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_1) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)x_stride_b))));
      } else {
        condval = make_uint4(__pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var));
      }
      *(uint4*)(x_input_local + (i_1 * 8)) = condval;
      bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      uint4 condval_1;
      if ((((0 <= bs) && (0 <= bb)) && (bb < batch))) {
        condval_1 = *(uint4*)(residual + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_1) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)residual_stride_b))));
      } else {
        condval_1 = make_uint4(__pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1));
      }
      *(uint4*)(residual_local + (i_1 * 8)) = condval_1;
    } else {
      bfloat16_t broadcast_var_2 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(uint4*)(x_input_local + (i_1 * 8)) = make_uint4(__pack_nv_bfloat162(broadcast_var_2, broadcast_var_2), __pack_nv_bfloat162(broadcast_var_2, broadcast_var_2), __pack_nv_bfloat162(broadcast_var_2, broadcast_var_2), __pack_nv_bfloat162(broadcast_var_2, broadcast_var_2));
      bfloat16_t broadcast_var_3 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(uint4*)(residual_local + (i_1 * 8)) = make_uint4(__pack_nv_bfloat162(broadcast_var_3, broadcast_var_3), __pack_nv_bfloat162(broadcast_var_3, broadcast_var_3), __pack_nv_bfloat162(broadcast_var_3, broadcast_var_3), __pack_nv_bfloat162(broadcast_var_3, broadcast_var_3));
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 10; ++i_2) {
    uint2 __1;
      uint2 v_ = *(uint2*)(x_input_local + (i_2 * 4));
      uint2 v__1 = *(uint2*)(residual_local + (i_2 * 4));
      *(uint1*)(&(__1.x)) = tl::to_uint1(tl::add2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v_.x))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__1.x)))));
      *(uint1*)(&(__1.y)) = tl::to_uint1(tl::add2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v_.y))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__1.y)))));
    *(uint2*)(x_input_local + (i_2 * 4)) = __1;
    float4 __2;
    uint2 v__2 = *(uint2*)(x_input_local + (i_2 * 4));
    ((float2*)(&__2))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__2))[0]);
    ((float2*)(&__2))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__2))[1]);
    *(float4*)(x_local + (i_2 * 4)) = __2;
  }
  if (bs < seqlen) {
    #pragma unroll
    for (int i_3 = 0; i_3 < 5; ++i_3) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            *(uint4*)(residual_out + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_3) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)residual_out_stride_b)))) = *(uint4*)(x_input_local + (i_3 * 8));
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 10; ++i_4) {
    float4 __3;
      float4 v__3 = *(float4*)(x_local + (i_4 * 4));
      *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__3.x)), *(float2*)(&(v__3.x)));
      *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__3.z)), *(float2*)(&(v__3.z)));
    *(float4*)(y_local + (i_4 * 4)) = __3;
  }
  rstd_buf[0] = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int rv = 0; rv < 40; ++rv) {
    rstd_buf[0] = (rstd_buf[0] + y_local[(((rv % 5) * 8) + (rv / 5))]);
  }
  rstd_buf[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(rstd_buf[0], (&(workspace[0])));
  rstd_buf[0] = rsqrtf(((rstd_buf[0] / 0x1.4p+12f/*5.120000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  #pragma unroll
  for (int i_5 = 0; i_5 < 10; ++i_5) {
    float4 __4;
      float4 __5;
        float4 v__4 = *(float4*)(x_local + (i_5 * 4));
        float4 v__5 = make_float4(rstd_buf[0], rstd_buf[0], rstd_buf[0], rstd_buf[0]);
        *(float2*)(&(__5.x)) = tl::mul2(*(float2*)(&(v__4.x)), *(float2*)(&(v__5.x)));
        *(float2*)(&(__5.z)) = tl::mul2(*(float2*)(&(v__4.z)), *(float2*)(&(v__5.z)));
      float4 __6;
      uint2 v__6 = *(uint2*)(weight_local + (i_5 * 4));
      ((float2*)(&__6))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__6))[0]);
      ((float2*)(&__6))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__6))[1]);
      *(float2*)(&(__4.x)) = tl::mul2(*(float2*)(&(__5.x)), *(float2*)(&(__6.x)));
      *(float2*)(&(__4.z)) = tl::mul2(*(float2*)(&(__5.z)), *(float2*)(&(__6.z)));
    *(float4*)(y_local + (i_5 * 4)) = __4;
  }
  #pragma unroll
  for (int i_6 = 0; i_6 < 5; ++i_6) {
    bfloat16_t y_origin_local_cast[8];
    if (bs < seqlen) {
      for (int vec = 0; vec < 2; ++vec) {
        uint2 __7;
        float4 v__7 = *(float4*)(y_local + ((i_6 * 8) + (vec * 4)));
        (reinterpret_cast<__nv_bfloat162*>(&__7))[0] = __float22bfloat162_rn(((float2*)(&v__7))[0]);
        (reinterpret_cast<__nv_bfloat162*>(&__7))[1] = __float22bfloat162_rn(((float2*)(&v__7))[1]);
        *(uint2*)(y_origin_local_cast + (vec * 4)) = __7;
      }
    }
    if (bs < seqlen) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            *(uint4*)(y_origin + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_6) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)y_origin_stride_b)))) = *(uint4*)(y_origin_local_cast + 0);
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_7 = 0; i_7 < 10; ++i_7) {
    float4 __8;
    uint2 __9;
    float4 v__8 = *(float4*)(y_local + (i_7 * 4));
    (reinterpret_cast<__nv_bfloat162*>(&__9))[0] = __float22bfloat162_rn(((float2*)(&v__8))[0]);
    (reinterpret_cast<__nv_bfloat162*>(&__9))[1] = __float22bfloat162_rn(((float2*)(&v__8))[1]);
    ((float2*)(&__8))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&__9))[0]);
    ((float2*)(&__8))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&__9))[1]);
    *(float4*)(y_q_reshaped + (i_7 * 4)) = __8;
  }
  #pragma unroll
  for (int i_8 = 0; i_8 < 5; ++i_8) {
    float broadcast_var_4 = 0x0p+0f/*0.000000e+00*/;
    amax_cast_local_pack[i_8] = make_float2(broadcast_var_4, broadcast_var_4);
    #pragma unroll
    for (int rv_1 = 0; rv_1 < 4; ++rv_1) {
      amax_cast_local_pack[i_8] = tl::max2(amax_cast_local_pack[i_8], tl::abs2(*(float2*)(y_q_reshaped + ((i_8 * 8) + (rv_1 * 2)))));
    }
    amax_cast_local[i_8] = max((amax_cast_local_pack[i_8]).x, max((amax_cast_local_pack[i_8]).y, (0x0p+0f/*0.000000e+00*/ - (amax_cast_local_pack[i_8]).y)));
    amax_cast_local[i_8] = tl::AllReduce<tl::MaxOp, 16, 1, 0, tl::NamedBarrier<128>>::run(amax_cast_local[i_8]);
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 5; ++i_9) {
    amax_cast_local[i_9] = max(amax_cast_local[i_9], 0x1.a36e2eb1c432dp-14f/*1.000000e-04*/);
    float scale = (amax_cast_local[i_9] / 0x1.cp+8f/*4.480000e+02*/);
    float _reinterpret_tmp = scale;
    uint v__9 = ((((*(uint *)(&(_reinterpret_tmp))) - (uint)1) >> (uint)23) + (uint)1) - (uint)127;
    int v__10 = (127 - (*(int *)(&(v__9)))) << 23;
    scale_local[i_9] = (*(float *)(&(v__10)));
    float _reinterpret_tmp_1 = scale;
    uint v__11 = ((((*(uint *)(&(_reinterpret_tmp_1))) - (uint)1) >> (uint)23) + (uint)1) - (uint)127;
    sf_uint8_local[i_9] = ((uchar)((*(int *)(&(v__11))) + 127));
  }
  #pragma unroll
  for (int i_10 = 0; i_10 < 10; ++i_10) {
    fp8_e4_4_t __10;
    float4 __11;
      float4 v__12 = *(float4*)(y_q_reshaped + (i_10 * 4));
      float4 v__13 = make_float4(scale_local[(i_10 >> 1)], scale_local[(i_10 >> 1)], scale_local[(i_10 >> 1)], scale_local[(i_10 >> 1)]);
      *(float2*)(&(__11.x)) = tl::mul2(*(float2*)(&(v__12.x)), *(float2*)(&(v__13.x)));
      *(float2*)(&(__11.z)) = tl::mul2(*(float2*)(&(v__12.z)), *(float2*)(&(v__13.z)));
    (reinterpret_cast<__nv_fp8x2_storage_t*>(&__10))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__11))[0], __NV_SATFINITE, __NV_E4M3);
    (reinterpret_cast<__nv_fp8x2_storage_t*>(&__10))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__11))[1], __NV_SATFINITE, __NV_E4M3);
    *(fp8_e4_4_t*)(y_fp8_local + (i_10 * 4)) = __10;
  }
  if (bs < seqlen) {
    #pragma unroll
    for (int i_11 = 0; i_11 < 5; ++i_11) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            *(fp8_e4_8_t*)(y + ((((((int64_t)bs) * (int64_t)5120) + (((int64_t)i_11) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)bb) * ((int64_t)y_stride_b)))) = *(fp8_e4_8_t*)(y_fp8_local + (i_11 * 8));
          }
        }
      }
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
  if ((((int)threadIdx.x) % 16) == 0) {
    if (0 <= bs) {
      #pragma unroll
      for (int i_12 = 0; i_12 < 5; ++i_12) {
        if (bs < seqlen) {
          if (0 <= bb) {
            if (bb < batch) {
              sf[(((((((int64_t)bb) * ((((int64_t)seqlen) + (int64_t)3) >> (int64_t)2)) * (int64_t)160) + ((((((int64_t)i_12) * (int64_t)2) + (((int64_t)((int)threadIdx.x)) >> (int64_t)6)) * ((((int64_t)seqlen) + (int64_t)3) >> (int64_t)2)) * (int64_t)16)) + (((int64_t)bs) * (int64_t)4)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)4))] = sf_uint8_local[i_12];
            }
          }
        }
      }
    }
  }
}

