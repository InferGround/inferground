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

extern "C" __global__ void _get_candidate_compact_lens_kernel(const int* candidate_blocks, int* compact_lens, const int* valid_lens, int candidate_stride, int num_rows);
extern "C" __global__ void __launch_bounds__(32, 1) _get_candidate_compact_lens_kernel(const int* candidate_blocks, int* compact_lens, const int* valid_lens, int candidate_stride, int num_rows) {
  int token_sum[1];
  int valid_len = 0;
  int candidate_frag[4];
  int token_sum_result[1];
  token_sum[0] = 0;
  cudaGridDependencySynchronize();
  valid_len = valid_lens[((int64_t)((int)blockIdx.x))];
  for (int chunk_id = 0; chunk_id < 8; ++chunk_id) {
    *(int4*)(candidate_frag + 0) = *(int4*)(candidate_blocks + (((((int64_t)chunk_id) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)candidate_stride))));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int block_id = candidate_frag[i];
      if (0 <= block_id) {
        token_sum[0] = (min(max((valid_len - (block_id * 64)), 0), 64) + token_sum[0]);
      }
    }
  }
  token_sum[0] = tl::AllReduce<tl::SumOp, 32, 1, 0, tl::NamedBarrier<32>>::run(token_sum[0]);
  if (((int)threadIdx.x) < 1) {
    token_sum_result[0] = token_sum[0];
  }
  if (((int)threadIdx.x) == 0) {
    compact_lens[((int64_t)((int)blockIdx.x))] = token_sum_result[0];
  }
}

