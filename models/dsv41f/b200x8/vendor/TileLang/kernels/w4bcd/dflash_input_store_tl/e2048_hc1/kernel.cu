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

extern "C" __global__ void _dflash_input_store_kernel(bfloat16_t* out, const bfloat16_t* x, int n, int out_stride);
extern "C" __global__ void __launch_bounds__(128, 1) _dflash_input_store_kernel(bfloat16_t* out, const bfloat16_t* x, int n, int out_stride) {
  bfloat16_t x_frag[8];
  cudaGridDependencySynchronize();
  *(uint4*)(x_frag + 0) = *(uint4*)(x + (((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + (((int64_t)((int)blockIdx.y)) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)));
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(uint2*)(out + ((((((int64_t)((int)blockIdx.y)) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)i) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)out_stride)))) = *(uint2*)(x_frag + (i * 4));
  }
}

