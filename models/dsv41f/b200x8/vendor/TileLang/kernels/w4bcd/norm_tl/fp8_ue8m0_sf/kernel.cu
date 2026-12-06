#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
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
  bfloat16_t weight_local[32];
  bfloat16_t x_input_local[32];
  bfloat16_t residual_local[32];
  float x_local[32];
  float y_local[32];
  float rstd_buf[1];
  extern __shared__ __align__(1024) float workspace[];
  float y_q_reshaped[32];
  float2 amax_cast_local_pack[2];
  float amax_cast_local[2];
  float scale_local[2];
  uchar sf_uint8_local[2];
  fp8_e4_t y_fp8_local[32];
  bb = 0;
  bs = ((int)blockIdx.x);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(ulonglong4*)(weight_local + (i * 16)) = tl::load_global_256(&(*(ulonglong4*)(w + ((i * 2048) + (((int)threadIdx.x) * 16)))));
  }
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if (bs < seqlen) {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      ulonglong4 condval;
      if ((((0 <= bs) && (0 <= bb)) && (bb < batch))) {
        condval = tl::load_global_256(&(*(ulonglong4*)(x + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)x_stride_b))))));
      } else {
        condval = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(x_input_local + (i_1 * 16)) = condval;
      bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      ulonglong4 condval_1;
      if ((((0 <= bs) && (0 <= bb)) && (bb < batch))) {
        condval_1 = tl::load_global_256(&(*(ulonglong4*)(residual + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)residual_stride_b))))));
      } else {
        condval_1 = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1), tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1), tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1), tl::pack_bfloat16x4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1));
      }
      *(ulonglong4*)(residual_local + (i_1 * 16)) = condval_1;
    } else {
      bfloat16_t broadcast_var_2 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(ulonglong4*)(x_input_local + (i_1 * 16)) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2), tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2), tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2), tl::pack_bfloat16x4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2));
      bfloat16_t broadcast_var_3 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(ulonglong4*)(residual_local + (i_1 * 16)) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3), tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3), tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3), tl::pack_bfloat16x4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3));
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 8; ++i_2) {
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
    for (int i_3 = 0; i_3 < 2; ++i_3) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            tl::store_global_256(&(*(ulonglong4*)(residual_out + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_3) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)residual_out_stride_b))))), *(ulonglong4*)(x_input_local + (i_3 * 16)));
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 8; ++i_4) {
    float4 __3;
      float4 v__3 = *(float4*)(x_local + (i_4 * 4));
      *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__3.x)), *(float2*)(&(v__3.x)));
      *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__3.z)), *(float2*)(&(v__3.z)));
    *(float4*)(y_local + (i_4 * 4)) = __3;
  }
  rstd_buf[0] = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int rv = 0; rv < 32; ++rv) {
    rstd_buf[0] = (rstd_buf[0] + y_local[(((rv & 1) * 16) + (rv >> 1))]);
  }
  rstd_buf[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(rstd_buf[0], (&(workspace[0])));
  rstd_buf[0] = rsqrtf(((rstd_buf[0] / 0x1p+12f/*4.096000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  #pragma unroll
  for (int i_5 = 0; i_5 < 8; ++i_5) {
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
  for (int i_6 = 0; i_6 < 2; ++i_6) {
    bfloat16_t y_origin_local_cast[16];
    if (bs < seqlen) {
      for (int vec = 0; vec < 4; ++vec) {
        uint2 __7;
        float4 v__7 = *(float4*)(y_local + ((i_6 * 16) + (vec * 4)));
        (reinterpret_cast<__nv_bfloat162*>(&__7))[0] = __float22bfloat162_rn(((float2*)(&v__7))[0]);
        (reinterpret_cast<__nv_bfloat162*>(&__7))[1] = __float22bfloat162_rn(((float2*)(&v__7))[1]);
        *(uint2*)(y_origin_local_cast + (vec * 4)) = __7;
      }
    }
    if (bs < seqlen) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            tl::store_global_256(&(*(ulonglong4*)(y_origin + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_6) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)y_origin_stride_b))))), *(ulonglong4*)(y_origin_local_cast + 0));
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_7 = 0; i_7 < 8; ++i_7) {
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
  for (int i_8 = 0; i_8 < 2; ++i_8) {
    float broadcast_var_4 = 0x0p+0f/*0.000000e+00*/;
    amax_cast_local_pack[i_8] = make_float2(broadcast_var_4, broadcast_var_4);
    #pragma unroll
    for (int rv_1 = 0; rv_1 < 8; ++rv_1) {
      amax_cast_local_pack[i_8] = tl::max2(amax_cast_local_pack[i_8], tl::abs2(*(float2*)(y_q_reshaped + ((i_8 * 16) + (rv_1 * 2)))));
    }
    amax_cast_local[i_8] = max((amax_cast_local_pack[i_8]).x, max((amax_cast_local_pack[i_8]).y, (0x0p+0f/*0.000000e+00*/ - (amax_cast_local_pack[i_8]).y)));
    amax_cast_local[i_8] = tl::AllReduce<tl::MaxOp, 8, 1, 0, tl::NamedBarrier<128>>::run(amax_cast_local[i_8]);
  }
  float broadcast_var_5 = 0x1.a36e2eb1c432dp-14f/*1.000000e-04*/;
  float2 __10;
    float2 v__9 = *(float2*)(amax_cast_local + 0);
    float2 v__10 = make_float2(broadcast_var_5, broadcast_var_5);
    *(float2*)(&(__10.x)) = tl::max2(*(float2*)(&(v__9.x)), *(float2*)(&(v__10.x)));
  *(float2*)(amax_cast_local + 0) = __10;
  float broadcast_var_6 = 0x1.cp+8f/*4.480000e+02*/;
  float2 __11;
    float2 v__11 = *(float2*)(amax_cast_local + 0);
    float2 v__12 = make_float2(broadcast_var_6, broadcast_var_6);
    __11.x = (v__11.x/v__12.x);
    __11.y = (v__11.y/v__12.y);
  float2 scale = __11;
  int broadcast_var_7 = 127;
  uint broadcast_var_8 = (uint)1;
  uint broadcast_var_9 = (uint)23;
  uint broadcast_var_10 = (uint)1;
  uint broadcast_var_11 = (uint)127;
  int broadcast_var_12 = 23;
  int2 __12;
    int2 __13;
      int2 v__13 = make_int2(broadcast_var_7, broadcast_var_7);
      uint2 __14;
        uint2 __15;
          uint2 __16;
            uint2 __17;
              float2 _reinterpret_tmp = scale;
              uint2 v__14 = *(uint2 *)(&(_reinterpret_tmp));
              uint2 v__15 = make_uint2(broadcast_var_8, broadcast_var_8);
              __17.x = (v__14.x-v__15.x);
              __17.y = (v__14.y-v__15.y);
            uint2 v__16 = make_uint2(broadcast_var_9, broadcast_var_9);
            __16.x = (__17.x >> v__16.x);
            __16.y = (__17.y >> v__16.y);
          uint2 v__17 = make_uint2(broadcast_var_10, broadcast_var_10);
          __15.x = (__16.x+v__17.x);
          __15.y = (__16.y+v__17.y);
        uint2 v__18 = make_uint2(broadcast_var_11, broadcast_var_11);
        __14.x = (__15.x-v__18.x);
        __14.y = (__15.y-v__18.y);
      uint2 _reinterpret_tmp_1 = __14;
      int2 v__19 = *(int2 *)(&(_reinterpret_tmp_1));
      __13.x = (v__13.x-v__19.x);
      __13.y = (v__13.y-v__19.y);
    int2 v__20 = make_int2(broadcast_var_12, broadcast_var_12);
    __12.x = (__13.x << v__20.x);
    __12.y = (__13.y << v__20.y);
  int2 _reinterpret_tmp_2 = __12;
  *(float2*)(scale_local + 0) = (*(float2 *)(&(_reinterpret_tmp_2)));
  uint broadcast_var_13 = (uint)1;
  uint broadcast_var_14 = (uint)23;
  uint broadcast_var_15 = (uint)1;
  uint broadcast_var_16 = (uint)127;
  int broadcast_var_17 = 127;
  uchar2 __18;
  int2 __19;
    uint2 __20;
      uint2 __21;
        uint2 __22;
          uint2 __23;
            float2 _reinterpret_tmp_3 = scale;
            uint2 v__21 = *(uint2 *)(&(_reinterpret_tmp_3));
            uint2 v__22 = make_uint2(broadcast_var_13, broadcast_var_13);
            __23.x = (v__21.x-v__22.x);
            __23.y = (v__21.y-v__22.y);
          uint2 v__23 = make_uint2(broadcast_var_14, broadcast_var_14);
          __22.x = (__23.x >> v__23.x);
          __22.y = (__23.y >> v__23.y);
        uint2 v__24 = make_uint2(broadcast_var_15, broadcast_var_15);
        __21.x = (__22.x+v__24.x);
        __21.y = (__22.y+v__24.y);
      uint2 v__25 = make_uint2(broadcast_var_16, broadcast_var_16);
      __20.x = (__21.x-v__25.x);
      __20.y = (__21.y-v__25.y);
    uint2 _reinterpret_tmp_4 = __20;
    int2 v__26 = *(int2 *)(&(_reinterpret_tmp_4));
    int2 v__27 = make_int2(broadcast_var_17, broadcast_var_17);
    __19.x = (v__26.x+v__27.x);
    __19.y = (v__26.y+v__27.y);
  __18.x=((uchar)(__19.x));
  __18.y=((uchar)(__19.y));
  *(uchar2*)(sf_uint8_local + 0) = __18;
  #pragma unroll
  for (int i_9 = 0; i_9 < 8; ++i_9) {
    fp8_e4_4_t __24;
    float4 __25;
      float4 v__28 = *(float4*)(y_q_reshaped + (i_9 * 4));
      float4 v__29 = make_float4(scale_local[(i_9 >> 2)], scale_local[(i_9 >> 2)], scale_local[(i_9 >> 2)], scale_local[(i_9 >> 2)]);
      *(float2*)(&(__25.x)) = tl::mul2(*(float2*)(&(v__28.x)), *(float2*)(&(v__29.x)));
      *(float2*)(&(__25.z)) = tl::mul2(*(float2*)(&(v__28.z)), *(float2*)(&(v__29.z)));
    (reinterpret_cast<__nv_fp8x2_storage_t*>(&__24))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__25))[0], __NV_SATFINITE, __NV_E4M3);
    (reinterpret_cast<__nv_fp8x2_storage_t*>(&__24))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__25))[1], __NV_SATFINITE, __NV_E4M3);
    *(fp8_e4_4_t*)(y_fp8_local + (i_9 * 4)) = __24;
  }
  if (bs < seqlen) {
    #pragma unroll
    for (int i_10 = 0; i_10 < 2; ++i_10) {
      if (0 <= bs) {
        if (0 <= bb) {
          if (bb < batch) {
            *(fp8_e4_16_t*)(y + ((((((int64_t)bs) * (int64_t)4096) + (((int64_t)i_10) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)bb) * ((int64_t)y_stride_b)))) = *(fp8_e4_16_t*)(y_fp8_local + (i_10 * 16));
          }
        }
      }
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
  if ((((int)threadIdx.x) % 8) == 0) {
    if (0 <= bs) {
      #pragma unroll
      for (int i_11 = 0; i_11 < 2; ++i_11) {
        if (bs < seqlen) {
          if (0 <= bb) {
            if (bb < batch) {
              sf[(((((((int64_t)bb) * ((((int64_t)seqlen) + (int64_t)3) >> (int64_t)2)) * (int64_t)128) + ((((((int64_t)i_11) * (int64_t)4) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5)) * ((((int64_t)seqlen) + (int64_t)3) >> (int64_t)2)) * (int64_t)16)) + (((int64_t)bs) * (int64_t)4)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)3))] = sf_uint8_local[i_11];
            }
          }
        }
      }
    }
  }
}

