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
#include <tl_templates/cuda/cuda_fp4.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _store_kv_cache_kernel(const bfloat16_t* kv, fp8_e4_t* kv_cache_sf, fp4_e2_t* kv_cache_value, const int* slot_mapping, int n, int num_blocks, int stride_kvcache_sf_block);
extern "C" __global__ void __launch_bounds__(64, 1) _store_kv_cache_kernel(const bfloat16_t* kv, fp8_e4_t* kv_cache_sf, fp4_e2_t* kv_cache_value, const int* slot_mapping, int n, int num_blocks, int stride_kvcache_sf_block) {
  int slot_idx[1];
  bfloat16_t channel[64];
  uint1 channel_amax_pack[4];
  bfloat16_t channel_amax[4];
  fp8_e4_t sf_local[4];
  float scale_local[4];
  fp4_e2_2_t cast_result_packed[32];
  cudaGridDependencySynchronize();
  int condval;
  if ((((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 3)) < n)) {
    condval = slot_mapping[((((int64_t)((int)blockIdx.x)) * (int64_t)8) + (((int64_t)((int)threadIdx.x)) >> (int64_t)3))];
  } else {
    condval = 0;
  }
  slot_idx[0] = condval;
  if (n <= ((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 3))) {
    slot_idx[0] = -1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    ulonglong4 condval_1;
    if ((((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 3)) < n)) {
      condval_1 = tl::load_global_256(&(*(ulonglong4*)(kv + (((((int64_t)((int)blockIdx.x)) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)64)) + (((int64_t)i) * (int64_t)16)))));
    } else {
      condval_1 = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
    }
    *(ulonglong4*)(channel + (i * 16)) = condval_1;
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    channel_amax_pack[i_1] = make_uint1(__pack_nv_bfloat162(broadcast_var_1, broadcast_var_1));
    #pragma unroll
    for (int rv = 0; rv < 8; ++rv) {
      channel_amax_pack[i_1] = tl::to_uint1(tl::max2(tl::from_uint1<__nv_bfloat162>(channel_amax_pack[i_1]), tl::from_uint1<__nv_bfloat162>(tl::to_uint1(tl::abs2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(channel + ((i_1 * 16) + (rv * 2)))))))));
    }
    channel_amax[i_1] = cutlass::bfloat16_t(__hmax((bfloat16_t(((nv_bfloat162*)(&(channel_amax_pack[i_1])))->x)).to_nv_bfloat16(), (cutlass::bfloat16_t(__hmax((bfloat16_t(((nv_bfloat162*)(&(channel_amax_pack[i_1])))->y)).to_nv_bfloat16(), ((bfloat16_t(0x0p+0f/*0.000000e+00*/) - bfloat16_t(((nv_bfloat162*)(&(channel_amax_pack[i_1])))->y))).to_nv_bfloat16()))).to_nv_bfloat16()));
  }
  float broadcast_var_2 = 0x1.8p-7f/*1.171875e-02*/;
  float broadcast_var_3 = 0x1.5555555555555p-3f/*1.666667e-01*/;
  float broadcast_var_4 = 0x1.cp+8f/*4.480000e+02*/;
  fp8_e4_4_t __1;
  float4 __2;
    float4 __3;
      float4 __4;
        float4 __5;
        uint2 v_ = *(uint2*)(channel_amax + 0);
        ((float2*)(&__5))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
        ((float2*)(&__5))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
        float4 v__1 = make_float4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
        *(float2*)(&(__4.x)) = tl::max2(*(float2*)(&(__5.x)), *(float2*)(&(v__1.x)));
        *(float2*)(&(__4.z)) = tl::max2(*(float2*)(&(__5.z)), *(float2*)(&(v__1.z)));
      float4 v__2 = make_float4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
      *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(__4.x)), *(float2*)(&(v__2.x)));
      *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(__4.z)), *(float2*)(&(v__2.z)));
    float4 v__3 = make_float4(broadcast_var_4, broadcast_var_4, broadcast_var_4, broadcast_var_4);
    *(float2*)(&(__2.x)) = tl::min2(*(float2*)(&(__3.x)), *(float2*)(&(v__3.x)));
    *(float2*)(&(__2.z)) = tl::min2(*(float2*)(&(__3.z)), *(float2*)(&(v__3.z)));
  (reinterpret_cast<__nv_fp8x2_storage_t*>(&__1))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__2))[0], __NV_SATFINITE, __NV_E4M3);
  (reinterpret_cast<__nv_fp8x2_storage_t*>(&__1))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__2))[1], __NV_SATFINITE, __NV_E4M3);
  *(fp8_e4_4_t*)(sf_local + 0) = __1;
  float broadcast_var_5 = 0x1p+0f/*1.000000e+00*/;
  float4 __6;
    float4 v__4 = make_float4(broadcast_var_5, broadcast_var_5, broadcast_var_5, broadcast_var_5);
    float4 __7;
    fp8_e4_4_t v__5 = *(fp8_e4_4_t*)(sf_local + 0);
    ((float2*)(&__7))[0] = __tl_cvt_fp8x2_to_float2((reinterpret_cast<__nv_fp8x2_storage_t*>(&v__5))[0], __NV_E4M3);
    ((float2*)(&__7))[1] = __tl_cvt_fp8x2_to_float2((reinterpret_cast<__nv_fp8x2_storage_t*>(&v__5))[1], __NV_E4M3);
    __6.x = (v__4.x/__7.x);
    __6.y = (v__4.y/__7.y);
    __6.z = (v__4.z/__7.z);
    __6.w = (v__4.w/__7.w);
  *(float4*)(scale_local + 0) = __6;
  #pragma unroll
  for (int i_2 = 0; i_2 < 16; ++i_2) {
    fp4_e2_4_t __8;
    float4 __9;
      float4 __10;
      uint2 v__6 = *(uint2*)(channel + (i_2 * 4));
      ((float2*)(&__10))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__6))[0]);
      ((float2*)(&__10))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__6))[1]);
      float4 v__7 = make_float4(scale_local[(i_2 >> 2)], scale_local[(i_2 >> 2)], scale_local[(i_2 >> 2)], scale_local[(i_2 >> 2)]);
      *(float2*)(&(__9.x)) = tl::mul2(*(float2*)(&(__10.x)), *(float2*)(&(v__7.x)));
      *(float2*)(&(__9.z)) = tl::mul2(*(float2*)(&(__10.z)), *(float2*)(&(v__7.z)));
    (reinterpret_cast<uint8_t*>(&__8))[0] = __tl_cvt_float2_to_fp4x2(((float2*)(&__9))[0]);
    (reinterpret_cast<uint8_t*>(&__8))[1] = __tl_cvt_float2_to_fp4x2(((float2*)(&__9))[1]);
    *(fp4_e2_4_t*)(cast_result_packed + (i_2 * 2)) = __8;
  }
  if (slot_idx[0] != -1) {
    if (0 <= slot_idx[0]) {
      if ((slot_idx[0] >> 6) < num_blocks) {
        tl::store_global_256(&(*(fp4_e2_64_t*)(kv_cache_value + ((((int64_t)slot_idx[(int64_t)0]) * (int64_t)256) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)32)))), *(fp4_e2_64_t*)(cast_result_packed + 0));
      }
    }
  }
  if (slot_idx[0] != -1) {
    if (0 <= slot_idx[0]) {
      if ((slot_idx[0] >> 6) < num_blocks) {
        *(fp8_e4_4_t*)(kv_cache_sf + ((((((int64_t)slot_idx[(int64_t)0]) & (int64_t)63) * (int64_t)32) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)) + ((((int64_t)slot_idx[(int64_t)0]) >> (int64_t)6) * ((int64_t)stride_kvcache_sf_block)))) = *(fp8_e4_4_t*)(sf_local + 0);
      }
    }
  }
}

