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

extern "C" __global__ void _restore_candidate_indices_inplace_kernel(const int* candidate_blocks, int* compact_indices, const int* output_idx_offset, int candidate_stride, int index_stride, int num_rows);
extern "C" __global__ void __launch_bounds__(128, 1) _restore_candidate_indices_inplace_kernel(const int* candidate_blocks, int* compact_indices, const int* output_idx_offset, int candidate_stride, int index_stride, int num_rows) {
  int offset = 0;
  int compact_frag[4];
  extern __shared__ __align__(1024) int candidate_shared[];
  int restored_indices[4];
  cudaGridDependencySynchronize();
  offset = output_idx_offset[((int64_t)((int)blockIdx.y))];
  *(int4*)(compact_frag + 0) = *(int4*)(compact_indices + (((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.y)) * ((int64_t)index_stride))));
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(int4*)(candidate_shared + ((i * 512) + (((int)threadIdx.x) * 4))) = *(int4*)(candidate_blocks + (((((int64_t)i) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.y)) * ((int64_t)candidate_stride))));
  }
  int broadcast_var = -1;
  *(int4*)(restored_indices + 0) = make_int4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  __syncthreads();
  for (int i_s = 0; i_s < 4; ++i_s) {
    int compact_idx = compact_frag[i_s];
    if ((0 <= compact_idx) && (compact_idx < 65536)) {
      if (0 <= candidate_shared[(compact_idx >> 6)]) {
        restored_indices[i_s] = ((candidate_shared[(compact_idx >> 6)] * 64) + (compact_idx & 63));
      }
    }
  }
  for (int i_s_1 = 0; i_s_1 < 4; ++i_s_1) {
    int compact_idx_1 = compact_frag[i_s_1];
    if ((0 <= compact_idx_1) && (compact_idx_1 < 65536)) {
      if (0 <= candidate_shared[(compact_idx_1 >> 6)]) {
        restored_indices[i_s_1] = (restored_indices[i_s_1] + offset);
      }
    }
  }
  *(int4*)(compact_indices + (((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.y)) * ((int64_t)index_stride)))) = *(int4*)(restored_indices + 0);
}

