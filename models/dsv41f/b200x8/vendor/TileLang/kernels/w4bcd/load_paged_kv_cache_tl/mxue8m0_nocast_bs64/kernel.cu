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

extern "C" __global__ void _load_paged_kv_cache_kernel(fp8_e4_t* kv, const int* kv_cache_sf, const fp8_e4_t* kv_cache_value, int* kv_sf, const int* load_segments, int num_segments, int stride_kvcache_sf, int stride_kvcache_sf_block, int stride_kvcache_value, int stride_kvcache_value_block);
extern "C" __global__ void __launch_bounds__(256, 1) _load_paged_kv_cache_kernel(fp8_e4_t* kv, const int* kv_cache_sf, const fp8_e4_t* kv_cache_value, int* kv_sf, const int* load_segments, int num_segments, int stride_kvcache_sf, int stride_kvcache_sf_block, int stride_kvcache_value, int stride_kvcache_value_block) {
  fp8_e4_t value_frag[32];
  int sf_frag[1];
  cudaGridDependencySynchronize();
  int src_block_id = load_segments[(((int64_t)((int)blockIdx.x)) * (int64_t)4)];
  int src_begin = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)1)];
  int src_end = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)2)];
  int dst_offset = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)3)];
  if (-1 < src_block_id) {
    if ((src_begin <= (((int)threadIdx.x) >> 2)) && ((((int)threadIdx.x) >> 2) < src_end)) {
      *(fp8_e4_32_t*)(value_frag + 0) = tl::load_global_256(&(*(fp8_e4_32_t*)(kv_cache_value + ((((((int64_t)((int)threadIdx.x)) & (int64_t)3) * (int64_t)32) + (((int64_t)src_block_id) * ((int64_t)stride_kvcache_value_block))) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)2) * ((int64_t)stride_kvcache_value))))));
    }
    if ((src_begin <= (((int)threadIdx.x) & 63)) && ((((int)threadIdx.x) & 63) < src_end)) {
      sf_frag[0] = kv_cache_sf[((((int64_t)src_block_id) * ((int64_t)stride_kvcache_sf_block)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * ((int64_t)stride_kvcache_sf)))];
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      fp8_e4_t broadcast_var = fp8_e4_t(0x0p+0f/*0.000000e+00*/);
      *(fp8_e4_4_t*)(value_frag + (i * 4)) = tl::broadcast<fp8_e4_4_t>(broadcast_var);
    }
    sf_frag[0] = 0;
  }
  if ((src_begin <= (((int)threadIdx.x) >> 2)) && ((((int)threadIdx.x) >> 2) < src_end)) {
    tl::store_global_256(&(*(fp8_e4_32_t*)(kv + (((((int64_t)dst_offset) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) * (int64_t)32)) - (((int64_t)src_begin) * (int64_t)128)))), *(fp8_e4_32_t*)(value_frag + 0));
  }
  if ((((int)threadIdx.x) >> 6) == 0) {
    if ((src_begin <= (((int)threadIdx.x) & 63)) && ((((int)threadIdx.x) & 63) < src_end)) {
      kv_sf[((((int64_t)dst_offset) + (((int64_t)((int)threadIdx.x)) & (int64_t)63)) - ((int64_t)src_begin))] = sf_frag[0];
    }
  }
}

