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

extern "C" __global__ void _expand_swa_index_kernel(int* output, const int* pivots, int n);
extern "C" __global__ void __launch_bounds__(128, 1) _expand_swa_index_kernel(int* output, const int* pivots, int n) {
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if ((((((int)blockIdx.x) * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < n) {
      int condval;
      if (((((int)threadIdx.x) & 63) < pivots[((((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)4)) + (int64_t)1)])) {
        condval = (pivots[(((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)4))] + (((int)threadIdx.x) & 63));
      } else {
        int condval_1;
        if (((((int)threadIdx.x) & 63) < (pivots[((((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)4)) + (int64_t)1)] + pivots[((((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)4)) + (int64_t)3)]))) {
          condval_1 = ((pivots[((((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)4)) + (int64_t)2)] + (((int)threadIdx.x) & 63)) - pivots[((((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)4)) + (int64_t)1)]);
        } else {
          condval_1 = -1;
        }
        condval = condval_1;
      }
      output[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + (((int64_t)i) * (int64_t)128)) + ((int64_t)((int)threadIdx.x)))] = condval;
    }
  }
}

