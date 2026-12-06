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

extern "C" __global__ void _load_paged_kv_cache_kernel(bfloat16_t* kv, const bfloat16_t* kv_cache_value, const int* load_segments, int num_segments, int stride_kvcache_value, int stride_kvcache_value_block);
extern "C" __global__ void __launch_bounds__(256, 1) _load_paged_kv_cache_kernel(bfloat16_t* kv, const bfloat16_t* kv_cache_value, const int* load_segments, int num_segments, int stride_kvcache_value, int stride_kvcache_value_block) {
  cudaGridDependencySynchronize();
  int src_block_id = load_segments[(((int64_t)((int)blockIdx.x)) * (int64_t)4)];
  int src_begin = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)1)];
  int src_end = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)2)];
  int dst_offset = load_segments[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + (int64_t)3)];
  if ((src_begin <= ((((int)blockIdx.y) * 8) + (((int)threadIdx.x) >> 5))) && (((((int)blockIdx.y) * 8) + (((int)threadIdx.x) >> 5)) < src_end)) {
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    uint2 condval;
    if ((-1 < src_block_id)) {
      condval = *(uint2*)(kv_cache_value + ((((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)4) + (((int64_t)src_block_id) * ((int64_t)stride_kvcache_value_block))) + (((((int64_t)((int)blockIdx.y)) * (int64_t)8) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5)) * ((int64_t)stride_kvcache_value))));
    } else {
      condval = make_uint2(__pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var));
    }
    *(uint2*)(kv + ((((((int64_t)((int)blockIdx.y)) * (int64_t)1024) + (((int64_t)dst_offset) * (int64_t)128)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) - (((int64_t)src_begin) * (int64_t)128))) = condval;
  }
}

