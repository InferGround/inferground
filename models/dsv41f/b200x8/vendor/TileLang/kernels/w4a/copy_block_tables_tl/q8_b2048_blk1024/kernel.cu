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

extern "C" __global__ void _copy_block_tables_kernel(const int* block_tables_in, const int* block_tables_offsets, int* block_tables_out, const int* cu_seqlens_q, const int* seqlens_q, int n_seq, int total_blocks, int total_q);
extern "C" __global__ void __launch_bounds__(128, 1) _copy_block_tables_kernel(const int* block_tables_in, const int* block_tables_offsets, int* block_tables_out, const int* cu_seqlens_q, const int* seqlens_q, int n_seq, int total_blocks, int total_q) {
  cudaGridDependencySynchronize();
  int sq = seqlens_q[((int64_t)((int)blockIdx.x))];
  int condval;
  if ((((int)blockIdx.x) == 0)) {
    condval = 0;
  } else {
    condval = cu_seqlens_q[(((int64_t)((int)blockIdx.x)) - (int64_t)1)];
  }
  int q_base = condval;
  if (((int)blockIdx.y) < sq) {
    if (((q_base + ((int)blockIdx.y)) < total_q) && (0 <= (q_base + ((int)blockIdx.y)))) {
      for (int block_chunk_idx = 0; block_chunk_idx < 2; ++block_chunk_idx) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if ((((block_chunk_idx * 1024) + (i * 128)) + ((int)threadIdx.x)) < (block_tables_offsets[(((int64_t)((int)blockIdx.x)) + (int64_t)1)] - block_tables_offsets[((int64_t)((int)blockIdx.x))])) {
            int condval_1;
            if (((0 <= ((((block_chunk_idx * 1024) + (i * 128)) + block_tables_offsets[((int64_t)((int)blockIdx.x))]) + ((int)threadIdx.x))) && (((((block_chunk_idx * 1024) + (i * 128)) + block_tables_offsets[((int64_t)((int)blockIdx.x))]) + ((int)threadIdx.x)) < total_blocks))) {
              condval_1 = block_tables_in[((((((int64_t)block_chunk_idx) * (int64_t)1024) + (((int64_t)i) * (int64_t)128)) + ((int64_t)block_tables_offsets[((int64_t)((int)blockIdx.x))])) + ((int64_t)((int)threadIdx.x)))];
            } else {
              condval_1 = 0;
            }
            block_tables_out[(((((((int64_t)q_base) * (int64_t)2048) + (((int64_t)((int)blockIdx.y)) * (int64_t)2048)) + (((int64_t)block_chunk_idx) * (int64_t)1024)) + (((int64_t)i) * (int64_t)128)) + ((int64_t)((int)threadIdx.x)))] = condval_1;
          }
        }
      }
    }
  }
}

