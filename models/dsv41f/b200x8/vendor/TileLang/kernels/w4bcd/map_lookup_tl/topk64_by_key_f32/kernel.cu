#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <math_constants.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _map_lookup_kernel(const int* key, float* out, const int* query, const float* value, int key_stride, int out_stride, int query_stride, int total_q, int value_stride);
extern "C" __global__ void __launch_bounds__(256, 1) _map_lookup_kernel(const int* key, float* out, const int* query, const float* value, int key_stride, int out_stride, int query_stride, int total_q, int value_stride) {
  int query_value = 0;
  int temp[4];
  cudaGridDependencySynchronize();
  query_value = query[(((int64_t)((int)blockIdx.x)) * ((int64_t)query_stride))];
  if (((int)threadIdx.x) == 0) {
    out[(((int64_t)((int)blockIdx.x)) * ((int64_t)out_stride))] = -CUDART_INF_F;
  }
  __syncthreads();
  if (((int)threadIdx.x) < 16) {
    *(int4*)(temp + 0) = *(int4*)(key + ((((int64_t)((int)threadIdx.x)) * (int64_t)4) + (((int64_t)((int)blockIdx.x)) * ((int64_t)key_stride))));
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    if ((((int)threadIdx.x) < 16) && (temp[i] == query_value)) {
      out[(((int64_t)((int)blockIdx.x)) * ((int64_t)out_stride))] = value[(((((int64_t)((int)threadIdx.x)) * (int64_t)4) + (((int64_t)((int)blockIdx.x)) * ((int64_t)value_stride))) + ((int64_t)i))];
    }
  }
}

