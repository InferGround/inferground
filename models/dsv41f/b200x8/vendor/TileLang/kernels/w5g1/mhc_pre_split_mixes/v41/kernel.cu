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

extern "C" __global__ void mhc_pre_split_mixes_fwd_cuda_kernel(float* __restrict__ comb_res_mix, const float* __restrict__ input_mixes, const float* __restrict__ mhc_base, const float* __restrict__ mhc_scale, float* __restrict__ post_layer_mix, float* __restrict__ pre_layer_mix, int num_tokens);
extern "C" __global__ void __launch_bounds__(128, 1) mhc_pre_split_mixes_fwd_cuda_kernel(float* __restrict__ comb_res_mix, const float* __restrict__ input_mixes, const float* __restrict__ mhc_base, const float* __restrict__ mhc_scale, float* __restrict__ post_layer_mix, float* __restrict__ pre_layer_mix, int num_tokens) {
  float input_mixes_frag[24];
  float pre_layer_mix_frag[24];
  float post_layer_mix_frag[4];
  float comb_res_mix_frag[16];
  if (((int)threadIdx.x) < 32) {
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      float broadcast_var = 0x0p+0f/*0.000000e+00*/;
      ulonglong4 condval;
      if ((((((int)blockIdx.x) * 32) + ((int)threadIdx.x)) < num_tokens)) {
        condval = tl::load_global_256(&(*(ulonglong4*)(input_mixes + (((((int64_t)((int)blockIdx.x)) * (int64_t)768) + (((int64_t)((int)threadIdx.x)) * (int64_t)24)) + (((int64_t)i) * (int64_t)8)))));
      } else {
        condval = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(input_mixes_frag + (i * 8)) = condval;
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 6; ++i_1) {
      if (i_1 < 1) {
        float broadcast_var_1 = 0x1p+0f/*1.000000e+00*/;
        float broadcast_var_2 = 0x1p+0f/*1.000000e+00*/;
        float broadcast_var_3 = 0x0p+0f/*0.000000e+00*/;
        float broadcast_var_4 = 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/;
        float4 __1;
          float4 __2;
            float4 v_ = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
            float4 __3;
              float4 v__1 = make_float4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
              float4 __4;
              float4 __5;
                float4 v__2 = make_float4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
                float4 __6;
                  float4 v__3 = *(float4*)(input_mixes_frag + 0);
                  float4 v__4 = make_float4(mhc_scale[0], mhc_scale[0], mhc_scale[0], mhc_scale[0]);
                  float4 v__5 = *(float4*)(mhc_base + 0);
                  *(float2*)(&(__6.x)) = tl::fma2(*(float2*)(&(v__3.x)), *(float2*)(&(v__4.x)), *(float2*)(&(v__5.x)));
                  *(float2*)(&(__6.z)) = tl::fma2(*(float2*)(&(v__3.z)), *(float2*)(&(v__4.z)), *(float2*)(&(v__5.z)));
                *(float2*)(&(__5.x)) = tl::sub2(*(float2*)(&(v__2.x)), *(float2*)(&(__6.x)));
                *(float2*)(&(__5.z)) = tl::sub2(*(float2*)(&(v__2.z)), *(float2*)(&(__6.z)));
              __4.x = expf(__5.x);
              __4.y = expf(__5.y);
              __4.z = expf(__5.z);
              __4.w = expf(__5.w);
              *(float2*)(&(__3.x)) = tl::add2(*(float2*)(&(v__1.x)), *(float2*)(&(__4.x)));
              *(float2*)(&(__3.z)) = tl::add2(*(float2*)(&(v__1.z)), *(float2*)(&(__4.z)));
            __2.x = (v_.x/__3.x);
            __2.y = (v_.y/__3.y);
            __2.z = (v_.z/__3.z);
            __2.w = (v_.w/__3.w);
          float4 v__6 = make_float4(broadcast_var_4, broadcast_var_4, broadcast_var_4, broadcast_var_4);
          *(float2*)(&(__1.x)) = tl::add2(*(float2*)(&(__2.x)), *(float2*)(&(v__6.x)));
          *(float2*)(&(__1.z)) = tl::add2(*(float2*)(&(__2.z)), *(float2*)(&(v__6.z)));
        *(float4*)(pre_layer_mix_frag + 0) = __1;
      }
    }
    float broadcast_var_5 = 0x1p+0f/*1.000000e+00*/;
    float broadcast_var_6 = 0x1p+0f/*1.000000e+00*/;
    float broadcast_var_7 = 0x0p+0f/*0.000000e+00*/;
    float broadcast_var_8 = 0x1p+1f/*2.000000e+00*/;
    float4 __7;
      float4 __8;
        float4 v__7 = make_float4(broadcast_var_5, broadcast_var_5, broadcast_var_5, broadcast_var_5);
        float4 __9;
          float4 v__8 = make_float4(broadcast_var_6, broadcast_var_6, broadcast_var_6, broadcast_var_6);
          float4 __10;
          float4 __11;
            float4 v__9 = make_float4(broadcast_var_7, broadcast_var_7, broadcast_var_7, broadcast_var_7);
            float4 __12;
              float4 v__10 = *(float4*)(input_mixes_frag + 4);
              float4 v__11 = make_float4(mhc_scale[1], mhc_scale[1], mhc_scale[1], mhc_scale[1]);
              float4 v__12 = *(float4*)(mhc_base + 4);
              *(float2*)(&(__12.x)) = tl::fma2(*(float2*)(&(v__10.x)), *(float2*)(&(v__11.x)), *(float2*)(&(v__12.x)));
              *(float2*)(&(__12.z)) = tl::fma2(*(float2*)(&(v__10.z)), *(float2*)(&(v__11.z)), *(float2*)(&(v__12.z)));
            *(float2*)(&(__11.x)) = tl::sub2(*(float2*)(&(v__9.x)), *(float2*)(&(__12.x)));
            *(float2*)(&(__11.z)) = tl::sub2(*(float2*)(&(v__9.z)), *(float2*)(&(__12.z)));
          __10.x = expf(__11.x);
          __10.y = expf(__11.y);
          __10.z = expf(__11.z);
          __10.w = expf(__11.w);
          *(float2*)(&(__9.x)) = tl::add2(*(float2*)(&(v__8.x)), *(float2*)(&(__10.x)));
          *(float2*)(&(__9.z)) = tl::add2(*(float2*)(&(v__8.z)), *(float2*)(&(__10.z)));
        __8.x = (v__7.x/__9.x);
        __8.y = (v__7.y/__9.y);
        __8.z = (v__7.z/__9.z);
        __8.w = (v__7.w/__9.w);
      float4 v__13 = make_float4(broadcast_var_8, broadcast_var_8, broadcast_var_8, broadcast_var_8);
      *(float2*)(&(__7.x)) = tl::mul2(*(float2*)(&(__8.x)), *(float2*)(&(v__13.x)));
      *(float2*)(&(__7.z)) = tl::mul2(*(float2*)(&(__8.z)), *(float2*)(&(v__13.z)));
    *(float4*)(post_layer_mix_frag + 0) = __7;
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      ulonglong4 __13;
        ulonglong4 v__14 = *(ulonglong4*)(input_mixes_frag + ((i_2 * 8) + 8));
        ulonglong4 v__15 = make_ulonglong4(*(unsigned long long*)&make_float2(mhc_scale[2], mhc_scale[2]), *(unsigned long long*)&make_float2(mhc_scale[2], mhc_scale[2]), *(unsigned long long*)&make_float2(mhc_scale[2], mhc_scale[2]), *(unsigned long long*)&make_float2(mhc_scale[2], mhc_scale[2]));
        ulonglong4 v__16 = tl::load_global_256(&(*(ulonglong4*)(mhc_base + ((i_2 * 8) + 8))));
        *(float2*)(&(__13.x)) = tl::fma2(*(float2*)(&(v__14.x)), *(float2*)(&(v__15.x)), *(float2*)(&(v__16.x)));
        *(float2*)(&(__13.y)) = tl::fma2(*(float2*)(&(v__14.y)), *(float2*)(&(v__15.y)), *(float2*)(&(v__16.y)));
        *(float2*)(&(__13.z)) = tl::fma2(*(float2*)(&(v__14.z)), *(float2*)(&(v__15.z)), *(float2*)(&(v__16.z)));
        *(float2*)(&(__13.w)) = tl::fma2(*(float2*)(&(v__14.w)), *(float2*)(&(v__15.w)), *(float2*)(&(v__16.w)));
      *(ulonglong4*)(comb_res_mix_frag + (i_2 * 8)) = __13;
    }
    if (((((int)blockIdx.x) * 32) + ((int)threadIdx.x)) < num_tokens) {
      #pragma unroll
      for (int i_3 = 0; i_3 < 6; ++i_3) {
        if (i_3 < 1) {
          *(float4*)(pre_layer_mix + (((((int64_t)((int)blockIdx.x)) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)i_3) * (int64_t)4))) = *(float4*)(pre_layer_mix_frag + 0);
        }
      }
      *(float4*)(post_layer_mix + ((((int64_t)((int)blockIdx.x)) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(float4*)(post_layer_mix_frag + 0);
      #pragma unroll
      for (int i_4 = 0; i_4 < 2; ++i_4) {
        tl::store_global_256(&(*(ulonglong4*)(comb_res_mix + (((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + (((int64_t)i_4) * (int64_t)8)))), *(ulonglong4*)(comb_res_mix_frag + (i_4 * 8)));
      }
    }
  }
}

