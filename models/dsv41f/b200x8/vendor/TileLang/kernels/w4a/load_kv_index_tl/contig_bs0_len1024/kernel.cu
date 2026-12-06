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

extern "C" __global__ void _load_kv_index_kernel(int* kv_index, const int* kv_index_offset_len, int n);
extern "C" __global__ void __launch_bounds__(128, 1) _load_kv_index_kernel(int* kv_index, const int* kv_index_offset_len, int n) {
  int index[8];
  cudaGridDependencySynchronize();
  int offset = kv_index_offset_len[(((int64_t)((int)blockIdx.x)) * (int64_t)2)];
  int length = kv_index_offset_len[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + (int64_t)1)];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(int4*)(index + (i * 4)) = (make_int4(((((i * 512) + (((int)threadIdx.x) * 4)) + offset))+(1*0), ((((i * 512) + (((int)threadIdx.x) * 4)) + offset))+(1*1), ((((i * 512) + (((int)threadIdx.x) * 4)) + offset))+(1*2), ((((i * 512) + (((int)threadIdx.x) * 4)) + offset))+(1*3)));
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    int condval;
    if ((((((i_1 >> 2) * 512) + (((int)threadIdx.x) * 4)) + (i_1 & 3)) < length)) {
      condval = index[i_1];
    } else {
      condval = -1;
    }
    index[i_1] = condval;
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    *(int4*)(kv_index + (((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + (((int64_t)i_2) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(int4*)(index + (i_2 * 4));
  }
}

