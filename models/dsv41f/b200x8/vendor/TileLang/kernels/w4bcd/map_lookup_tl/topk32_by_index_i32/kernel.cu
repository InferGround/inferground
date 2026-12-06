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

extern "C" __global__ void _map_lookup_kernel(int* out, const int* query, const int* value, int out_stride, int query_stride, int total_q, int value_stride);
extern "C" __global__ void __launch_bounds__(32, 1) _map_lookup_kernel(int* out, const int* query, const int* value, int out_stride, int query_stride, int total_q, int value_stride) {
  int query_value = 0;
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 32) + ((int)threadIdx.x)) < total_q) {
    query_value = query[(((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x))) * ((int64_t)query_stride))];
    if ((0 <= query_value) && (query_value < 32)) {
      int condval;
      if (((0 <= query_value) && (query_value < 32))) {
        condval = value[((((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x))) * ((int64_t)value_stride)) + ((int64_t)query_value))];
      } else {
        condval = 0;
      }
      out[(((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x))) * ((int64_t)out_stride))] = condval;
    } else {
      out[(((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x))) * ((int64_t)out_stride))] = -1;
    }
  }
}

