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

extern "C" __global__ void _convert_kv_index_kernel(const int* block_tables, const int* context_lens, int* topk_idxs, int b);
extern "C" __global__ void __launch_bounds__(128, 1) _convert_kv_index_kernel(const int* block_tables, const int* context_lens, int* topk_idxs, int b) {
  int topk_idxs_fragment[1];
  cudaGridDependencySynchronize();
  topk_idxs_fragment[0] = topk_idxs[(((((int64_t)((int)blockIdx.y)) * (int64_t)32) + (((int64_t)((int)blockIdx.x)) * (int64_t)8)) + (((int64_t)((int)threadIdx.x)) & (int64_t)7))];
  if ((((int)threadIdx.x) & 7) < context_lens[((((int64_t)((int)blockIdx.y)) * (int64_t)4) + ((int64_t)((int)blockIdx.x)))]) {
    int x = topk_idxs_fragment[0];
    int condval;
    if (((0 <= x) && (x < 4096))) {
      condval = block_tables[((((int64_t)((int)blockIdx.y)) * (int64_t)64) + (((int64_t)x) >> (int64_t)6))];
    } else {
      condval = 0;
    }
    int y = ((condval * 64) + (x & 63));
    topk_idxs_fragment[0] = y;
  } else {
    topk_idxs_fragment[0] = -1;
  }
  if ((((int)threadIdx.x) >> 3) == 0) {
    topk_idxs[(((((int64_t)((int)blockIdx.y)) * (int64_t)32) + (((int64_t)((int)blockIdx.x)) * (int64_t)8)) + (((int64_t)((int)threadIdx.x)) & (int64_t)7))] = topk_idxs_fragment[0];
  }
}

