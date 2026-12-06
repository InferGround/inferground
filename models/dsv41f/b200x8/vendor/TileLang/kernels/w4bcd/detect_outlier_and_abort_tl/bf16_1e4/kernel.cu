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

extern "C" __global__ void _detect_outlier_and_abort_kernel(const bfloat16_t* data, int64_t id, int numel);
extern "C" __global__ void __launch_bounds__(256, 1) _detect_outlier_and_abort_kernel(const bfloat16_t* data, int64_t id, int numel) {
  bfloat16_t values[4];
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    bfloat16_t condval;
    if (((((((int)blockIdx.x) * 1024) + (i * 256)) + ((int)threadIdx.x)) < numel)) {
      condval = data[(((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + (((int64_t)i) * (int64_t)256)) + ((int64_t)((int)threadIdx.x)))];
    } else {
      condval = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    }
    values[i] = condval;
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    if ((((((int)blockIdx.x) * 1024) + (i_1 * 256)) + ((int)threadIdx.x)) < numel) {
      if (((((float)values[i_1]) != ((float)values[i_1])) || (((float)values[i_1]) <= -0x1.388p+13f/*-1.000000e+04*/)) || (0x1.388p+13f/*1.000000e+04*/ <= ((float)values[i_1]))) {
        printf("outlier detected: id=%ld, value=%.9g, offset=%d\n", id, ((double)((float)values[i_1])), (((((int)blockIdx.x) * 1024) + (i_1 * 256)) + ((int)threadIdx.x)));
      }
      if (((((float)values[i_1]) != ((float)values[i_1])) || (((float)values[i_1]) <= -0x1.388p+13f/*-1.000000e+04*/)) || (0x1.388p+13f/*1.000000e+04*/ <= ((float)values[i_1]))) {
        device_assert((bool)0);
      }
    }
  }
}

