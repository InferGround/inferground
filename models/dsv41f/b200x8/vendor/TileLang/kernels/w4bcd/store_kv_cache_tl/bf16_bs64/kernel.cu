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

extern "C" __global__ void _store_kv_cache_kernel(const bfloat16_t* kv, bfloat16_t* kv_cache_value, const int* slot_mapping, int n, int stride_kv, int stride_kvcache_value, int stride_kvcache_value_block);
extern "C" __global__ void __launch_bounds__(256, 1) _store_kv_cache_kernel(const bfloat16_t* kv, bfloat16_t* kv_cache_value, const int* slot_mapping, int n, int stride_kv, int stride_kvcache_value, int stride_kvcache_value_block) {
  cudaGridDependencySynchronize();
  int condval;
  if ((((((int)blockIdx.x) * 32) + (((int)threadIdx.x) >> 3)) < n)) {
    condval = slot_mapping[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + (((int64_t)((int)threadIdx.x)) >> (int64_t)3))];
  } else {
    condval = -1;
  }
  int slot = condval;
  if (-1 < slot) {
    tl::store_global_256(&(*(ulonglong4*)(kv_cache_value + ((((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)16) + ((((int64_t)slot) >> (int64_t)6) * ((int64_t)stride_kvcache_value_block))) + ((((int64_t)slot) & (int64_t)63) * ((int64_t)stride_kvcache_value))))), tl::load_global_256(&(*(ulonglong4*)(kv + (((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)16) + (((((int64_t)((int)blockIdx.x)) * (int64_t)32) + (((int64_t)((int)threadIdx.x)) >> (int64_t)3)) * ((int64_t)stride_kv)))))));
  }
}

