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

extern "C" __global__ void _load_paged_kv_cache_kernel(bfloat16_t* kv, const uchar* kv_cache_sf, const fp8_e4_t* kv_cache_value, const int* load_segments, int num_segments, int stride_kvcache_sf, int stride_kvcache_sf_block, int stride_kvcache_value, int stride_kvcache_value_block);
extern "C" __global__ void __launch_bounds__(256, 1) _load_paged_kv_cache_kernel(bfloat16_t* kv, const uchar* kv_cache_sf, const fp8_e4_t* kv_cache_value, const int* load_segments, int num_segments, int stride_kvcache_sf, int stride_kvcache_sf_block, int stride_kvcache_value, int stride_kvcache_value_block) {
  float sf_float[1];
  cudaGridDependencySynchronize();
  int src_block_id = load_segments[(((int64_t)((int)blockIdx.x)) * (int64_t)4)];
  int src_begin = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)1)];
  int src_end = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)2)];
  int dst_offset = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)3)];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    if ((src_begin <= (((((int)blockIdx.y) * 32) + (i * 8)) + (((int)threadIdx.x) >> 5))) && ((((((int)blockIdx.y) * 32) + (i * 8)) + (((int)threadIdx.x) >> 5)) < src_end)) {
      if (src_block_id == -1) {
        bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
        tl::store_global_256(&(*(ulonglong4*)(kv + (((((((int64_t)((int)blockIdx.y)) * (int64_t)16384) + (((int64_t)i) * (int64_t)4096)) + (((int64_t)dst_offset) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) - (((int64_t)src_begin) * (int64_t)512)))), make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var)));
      } else {
        uint v_ = ((uint)kv_cache_sf[((((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)1) + (((int64_t)src_block_id) * ((int64_t)stride_kvcache_sf_block))) + ((((((int64_t)((int)blockIdx.y)) * (int64_t)32) + (((int64_t)i) * (int64_t)8)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5)) * ((int64_t)stride_kvcache_sf)))]) << (uint)23;
        sf_float[0] = (*(float *)(&(v_)));
        {
          fp8_e4_t kv_cache_value_local_cast_1[16];
          bfloat16_t kv_local_cast[16];
          *(fp8_e4_16_t*)(kv_cache_value_local_cast_1 + 0) = *(fp8_e4_16_t*)(kv_cache_value + ((((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)16) + (((int64_t)src_block_id) * ((int64_t)stride_kvcache_value_block))) + ((((((int64_t)((int)blockIdx.y)) * (int64_t)32) + (((int64_t)i) * (int64_t)8)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5)) * ((int64_t)stride_kvcache_value))));
          for (int channel = 0; channel < 4; ++channel) {
            uint2 __1;
            float4 __2;
              float4 __3;
              fp8_e4_4_t v__1 = *(fp8_e4_4_t*)(kv_cache_value_local_cast_1 + (channel * 4));
              ((float2*)(&__3))[0] = __tl_cvt_fp8x2_to_float2((reinterpret_cast<__nv_fp8x2_storage_t*>(&v__1))[0], __NV_E4M3);
              ((float2*)(&__3))[1] = __tl_cvt_fp8x2_to_float2((reinterpret_cast<__nv_fp8x2_storage_t*>(&v__1))[1], __NV_E4M3);
              float4 v__2 = make_float4(sf_float[0], sf_float[0], sf_float[0], sf_float[0]);
              *(float2*)(&(__2.x)) = tl::mul2(*(float2*)(&(__3.x)), *(float2*)(&(v__2.x)));
              *(float2*)(&(__2.z)) = tl::mul2(*(float2*)(&(__3.z)), *(float2*)(&(v__2.z)));
            (reinterpret_cast<__nv_bfloat162*>(&__1))[0] = __float22bfloat162_rn(((float2*)(&__2))[0]);
            (reinterpret_cast<__nv_bfloat162*>(&__1))[1] = __float22bfloat162_rn(((float2*)(&__2))[1]);
            *(uint2*)(kv_local_cast + (channel * 4)) = __1;
          }
          tl::store_global_256(&(*(ulonglong4*)(kv + (((((((int64_t)((int)blockIdx.y)) * (int64_t)16384) + (((int64_t)i) * (int64_t)4096)) + (((int64_t)dst_offset) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) - (((int64_t)src_begin) * (int64_t)512)))), *(ulonglong4*)(kv_local_cast + 0));
        }
      }
    }
  }
}

