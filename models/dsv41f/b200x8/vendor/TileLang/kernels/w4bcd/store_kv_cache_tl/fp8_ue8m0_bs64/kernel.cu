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

extern "C" __global__ void _store_kv_cache_kernel(const bfloat16_t* kv, uchar* kv_cache_sf, fp8_e4_t* kv_cache_value, const int* slot_mapping, int n, int num_blocks, int stride_kvcache_sf, int stride_kvcache_sf_block, int stride_kvcache_value, int stride_kvcache_value_block);
extern "C" __global__ void __launch_bounds__(64, 1) _store_kv_cache_kernel(const bfloat16_t* kv, uchar* kv_cache_sf, fp8_e4_t* kv_cache_value, const int* slot_mapping, int n, int num_blocks, int stride_kvcache_sf, int stride_kvcache_sf_block, int stride_kvcache_value, int stride_kvcache_value_block) {
  int slot_idx[2];
  bfloat16_t channel[64];
  uint1 channel_amax_pack[2];
  bfloat16_t channel_amax[2];
  float scale_local[2];
  uchar sf_local[2];
  fp8_e4_t cast_result[64];
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int condval;
    if (((((((int)blockIdx.x) * 8) + (i * 4)) + (((int)threadIdx.x) >> 4)) < n)) {
      condval = slot_mapping[(((((int64_t)((int)blockIdx.x)) * (int64_t)8) + (((int64_t)i) * (int64_t)4)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)4))];
    } else {
      condval = 0;
    }
    slot_idx[i] = condval;
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if (n <= (((((int)blockIdx.x) * 8) + (i_1 * 4)) + (((int)threadIdx.x) >> 4))) {
      slot_idx[i_1] = -1;
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 4; ++i_2) {
    if ((((((int)blockIdx.x) * 8) + ((i_2 >> 1) * 4)) + (((int)threadIdx.x) >> 4)) < n) {
      *(ulonglong4*)(channel + (i_2 * 16)) = tl::load_global_256(&(*(ulonglong4*)(kv + ((((((int64_t)((int)blockIdx.x)) * (int64_t)4096) + ((((int64_t)i_2) >> (int64_t)1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)32)) + ((((int64_t)i_2) & (int64_t)1) * (int64_t)16)))));
    } else {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(ulonglong4*)(channel + (i_2 * 16)) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
    }
  }
  #pragma unroll
  for (int i_3 = 0; i_3 < 2; ++i_3) {
    bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    channel_amax_pack[i_3] = make_uint1(__pack_nv_bfloat162(broadcast_var_1, broadcast_var_1));
    #pragma unroll
    for (int rv = 0; rv < 16; ++rv) {
      channel_amax_pack[i_3] = tl::to_uint1(tl::max2(tl::from_uint1<__nv_bfloat162>(channel_amax_pack[i_3]), tl::from_uint1<__nv_bfloat162>(tl::to_uint1(tl::abs2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(channel + ((i_3 * 32) + (rv * 2)))))))));
    }
    channel_amax[i_3] = cutlass::bfloat16_t(__hmax((bfloat16_t(((nv_bfloat162*)(&(channel_amax_pack[i_3])))->x)).to_nv_bfloat16(), (cutlass::bfloat16_t(__hmax((bfloat16_t(((nv_bfloat162*)(&(channel_amax_pack[i_3])))->y)).to_nv_bfloat16(), ((bfloat16_t(0x0p+0f/*0.000000e+00*/) - bfloat16_t(((nv_bfloat162*)(&(channel_amax_pack[i_3])))->y))).to_nv_bfloat16()))).to_nv_bfloat16()));
  }
  float broadcast_var_2 = 0x1.a36e2eb1c432dp-14f/*1.000000e-04*/;
  float broadcast_var_3 = 0x1.cp+8f/*4.480000e+02*/;
  float2 __1;
    float2 __2;
      float2 __3;
      uint1 v_ = *(uint1*)(channel_amax + 0);
      ((float2*)(&__3))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
      float2 v__1 = make_float2(broadcast_var_2, broadcast_var_2);
      *(float2*)(&(__2.x)) = tl::max2(*(float2*)(&(__3.x)), *(float2*)(&(v__1.x)));
    float2 v__2 = make_float2(broadcast_var_3, broadcast_var_3);
    __1.x = (__2.x/v__2.x);
    __1.y = (__2.y/v__2.y);
  float2 scale = __1;
  int broadcast_var_4 = 127;
  uint broadcast_var_5 = (uint)1;
  uint broadcast_var_6 = (uint)23;
  uint broadcast_var_7 = (uint)1;
  uint broadcast_var_8 = (uint)127;
  int broadcast_var_9 = 23;
  int2 __4;
    int2 __5;
      int2 v__3 = make_int2(broadcast_var_4, broadcast_var_4);
      uint2 __6;
        uint2 __7;
          uint2 __8;
            uint2 __9;
              float2 _reinterpret_tmp = scale;
              uint2 v__4 = *(uint2 *)(&(_reinterpret_tmp));
              uint2 v__5 = make_uint2(broadcast_var_5, broadcast_var_5);
              __9.x = (v__4.x-v__5.x);
              __9.y = (v__4.y-v__5.y);
            uint2 v__6 = make_uint2(broadcast_var_6, broadcast_var_6);
            __8.x = (__9.x >> v__6.x);
            __8.y = (__9.y >> v__6.y);
          uint2 v__7 = make_uint2(broadcast_var_7, broadcast_var_7);
          __7.x = (__8.x+v__7.x);
          __7.y = (__8.y+v__7.y);
        uint2 v__8 = make_uint2(broadcast_var_8, broadcast_var_8);
        __6.x = (__7.x-v__8.x);
        __6.y = (__7.y-v__8.y);
      uint2 _reinterpret_tmp_1 = __6;
      int2 v__9 = *(int2 *)(&(_reinterpret_tmp_1));
      __5.x = (v__3.x-v__9.x);
      __5.y = (v__3.y-v__9.y);
    int2 v__10 = make_int2(broadcast_var_9, broadcast_var_9);
    __4.x = (__5.x << v__10.x);
    __4.y = (__5.y << v__10.y);
  int2 _reinterpret_tmp_2 = __4;
  *(float2*)(scale_local + 0) = (*(float2 *)(&(_reinterpret_tmp_2)));
  uint broadcast_var_10 = (uint)1;
  uint broadcast_var_11 = (uint)23;
  uint broadcast_var_12 = (uint)1;
  uint broadcast_var_13 = (uint)127;
  int broadcast_var_14 = 127;
  uchar2 __10;
  int2 __11;
    uint2 __12;
      uint2 __13;
        uint2 __14;
          uint2 __15;
            float2 _reinterpret_tmp_3 = scale;
            uint2 v__11 = *(uint2 *)(&(_reinterpret_tmp_3));
            uint2 v__12 = make_uint2(broadcast_var_10, broadcast_var_10);
            __15.x = (v__11.x-v__12.x);
            __15.y = (v__11.y-v__12.y);
          uint2 v__13 = make_uint2(broadcast_var_11, broadcast_var_11);
          __14.x = (__15.x >> v__13.x);
          __14.y = (__15.y >> v__13.y);
        uint2 v__14 = make_uint2(broadcast_var_12, broadcast_var_12);
        __13.x = (__14.x+v__14.x);
        __13.y = (__14.y+v__14.y);
      uint2 v__15 = make_uint2(broadcast_var_13, broadcast_var_13);
      __12.x = (__13.x-v__15.x);
      __12.y = (__13.y-v__15.y);
    uint2 _reinterpret_tmp_4 = __12;
    int2 v__16 = *(int2 *)(&(_reinterpret_tmp_4));
    int2 v__17 = make_int2(broadcast_var_14, broadcast_var_14);
    __11.x = (v__16.x+v__17.x);
    __11.y = (v__16.y+v__17.y);
  __10.x=((uchar)(__11.x));
  __10.y=((uchar)(__11.y));
  *(uchar2*)(sf_local + 0) = __10;
  #pragma unroll
  for (int i_4 = 0; i_4 < 16; ++i_4) {
    fp8_e4_4_t __16;
    float4 __17;
      float4 __18;
      uint2 v__18 = *(uint2*)(channel + (i_4 * 4));
      ((float2*)(&__18))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__18))[0]);
      ((float2*)(&__18))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__18))[1]);
      float4 v__19 = make_float4(scale_local[(i_4 >> 3)], scale_local[(i_4 >> 3)], scale_local[(i_4 >> 3)], scale_local[(i_4 >> 3)]);
      *(float2*)(&(__17.x)) = tl::mul2(*(float2*)(&(__18.x)), *(float2*)(&(v__19.x)));
      *(float2*)(&(__17.z)) = tl::mul2(*(float2*)(&(__18.z)), *(float2*)(&(v__19.z)));
    (reinterpret_cast<__nv_fp8x2_storage_t*>(&__16))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__17))[0], __NV_SATFINITE, __NV_E4M3);
    (reinterpret_cast<__nv_fp8x2_storage_t*>(&__16))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__17))[1], __NV_SATFINITE, __NV_E4M3);
    *(fp8_e4_4_t*)(cast_result + (i_4 * 4)) = __16;
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 4; ++i_5) {
    if (slot_idx[(i_5 >> 1)] != -1) {
      if (0 <= slot_idx[(i_5 >> 1)]) {
        if ((slot_idx[(i_5 >> 1)] >> 6) < num_blocks) {
          *(fp8_e4_16_t*)(kv_cache_value + (((((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)32) + ((((int64_t)i_5) & (int64_t)1) * (int64_t)16)) + ((((int64_t)slot_idx[(((int64_t)i_5) >> (int64_t)1)]) >> (int64_t)6) * ((int64_t)stride_kvcache_value_block))) + ((((int64_t)slot_idx[(((int64_t)i_5) >> (int64_t)1)]) & (int64_t)63) * ((int64_t)stride_kvcache_value)))) = *(fp8_e4_16_t*)(cast_result + (i_5 * 16));
        }
      }
    }
  }
  #pragma unroll
  for (int i_6 = 0; i_6 < 2; ++i_6) {
    if (slot_idx[i_6] != -1) {
      if (0 <= slot_idx[i_6]) {
        if ((slot_idx[i_6] >> 6) < num_blocks) {
          kv_cache_sf[((((((int64_t)slot_idx[((int64_t)i_6)]) >> (int64_t)6) * ((int64_t)stride_kvcache_sf_block)) + ((((int64_t)slot_idx[((int64_t)i_6)]) & (int64_t)63) * ((int64_t)stride_kvcache_sf))) + (((int64_t)((int)threadIdx.x)) & (int64_t)15))] = ((uchar)((int)sf_local[i_6]));
        }
      }
    }
  }
}

