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

extern "C" __global__ void _load_state_to_cache_kernel(uchar* __restrict__ state_cache, const uchar* __restrict__ state_tensor, int cache_layer_stride, int cache_token_stride, int last_hit_position, int tensor_layer_stride, int tensor_token_stride);
extern "C" __global__ void __launch_bounds__(256, 1) _load_state_to_cache_kernel(uchar* __restrict__ state_cache, const uchar* __restrict__ state_tensor, int cache_layer_stride, int cache_token_stride, int last_hit_position, int tensor_layer_stride, int tensor_token_stride) {
  *(uint2*)(state_cache + ((((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)8) + (((int64_t)((int)blockIdx.x)) * ((int64_t)cache_layer_stride))) + (((((((int64_t)((int)blockIdx.y)) * (int64_t)16) + (((int64_t)((int)threadIdx.x)) >> (int64_t)4)) + ((int64_t)last_hit_position)) & (int64_t)63) * ((int64_t)cache_token_stride)))) = *(uint2*)(state_tensor + ((((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)8) + (((int64_t)((int)blockIdx.x)) * ((int64_t)tensor_layer_stride))) + (((((((int64_t)((int)blockIdx.y)) * (int64_t)16) + (((int64_t)((int)threadIdx.x)) >> (int64_t)4)) + ((int64_t)last_hit_position)) & (int64_t)255) * ((int64_t)tensor_token_stride))));
}

