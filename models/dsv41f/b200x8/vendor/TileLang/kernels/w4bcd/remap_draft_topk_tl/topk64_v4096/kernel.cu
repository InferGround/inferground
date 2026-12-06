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

extern "C" __global__ void _remap_draft_topk_kernel(float* aligned_logprobs, int* draft_local_ids, const int* draft_token_ids_pool, const int* draft_topk_index, const float* draft_topk_logprobs, int* identity_rows, const int* read_rows, const int* target_topk_index, int aligned_stride, int pool_rows, int target_stride, int total_q);
extern "C" __global__ void __launch_bounds__(256, 1) _remap_draft_topk_kernel(float* aligned_logprobs, int* draft_local_ids, const int* draft_token_ids_pool, const int* draft_topk_index, const float* draft_topk_logprobs, int* identity_rows, const int* read_rows, const int* target_topk_index, int aligned_stride, int pool_rows, int target_stride, int total_q) {
  int source_row = 0;
  int draft_token_id = 0;
  uint q_index_f[2];
  uint index_f[2];
  float value_f[2];
  extern __shared__ __align__(1024) float pool[];
  cudaGridDependencySynchronize();
  source_row = read_rows[((int64_t)((int)blockIdx.x))];
  int condval;
  if (((0 <= source_row) && (source_row < pool_rows))) {
    condval = draft_token_ids_pool[source_row];
  } else {
    condval = 0;
  }
  draft_token_id = condval;
  if (((int)threadIdx.x) == 0) {
    draft_local_ids[((int64_t)((int)blockIdx.x))] = -1;
    identity_rows[((int64_t)((int)blockIdx.x))] = ((int)blockIdx.x);
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (((i * 4) + (((int)threadIdx.x) >> 6)) < 1) {
      q_index_f[i] = ((uint)target_topk_index[(((((int64_t)i) * (int64_t)256) + (((int64_t)((int)blockIdx.x)) * ((int64_t)target_stride))) + ((int64_t)((int)threadIdx.x)))]);
      int condval_1;
      if (((0 <= source_row) && (source_row < pool_rows))) {
        condval_1 = draft_topk_index[(((((int64_t)i) * (int64_t)256) + (((int64_t)source_row) * (int64_t)64)) + ((int64_t)((int)threadIdx.x)))];
      } else {
        condval_1 = 0;
      }
      index_f[i] = ((uint)condval_1);
      float condval_2;
      if (((0 <= source_row) && (source_row < pool_rows))) {
        condval_2 = draft_topk_logprobs[(((((int64_t)i) * (int64_t)256) + (((int64_t)source_row) * (int64_t)64)) + ((int64_t)((int)threadIdx.x)))];
      } else {
        condval_2 = 0x0p+0f/*0.000000e+00*/;
      }
      value_f[i] = condval_2;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if (((i_1 * 4) + (((int)threadIdx.x) >> 6)) < 1) {
      if (q_index_f[i_1] == ((uint)draft_token_id)) {
        draft_local_ids[((int64_t)((int)blockIdx.x))] = ((i_1 * 256) + ((int)threadIdx.x));
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    if ((((i_2 * 4) + (((int)threadIdx.x) >> 6)) < 1) && ((q_index_f[i_2] / (uint)25856) < (uint)1)) {
      pool[q_index_f[i_2]] = -CUDART_INF_F;
    }
  }
  __syncthreads();
  __syncthreads();
  #pragma unroll
  for (int i_3 = 0; i_3 < 2; ++i_3) {
    if ((((i_3 * 4) + (((int)threadIdx.x) >> 6)) < 1) && ((index_f[i_3] / (uint)25856) < (uint)1)) {
      pool[index_f[i_3]] = value_f[i_3];
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i_4 = 0; i_4 < 2; ++i_4) {
    if ((((i_4 * 4) + (((int)threadIdx.x) >> 6)) < 1) && ((q_index_f[i_4] / (uint)25856) < (uint)1)) {
      aligned_logprobs[(((((int64_t)i_4) * (int64_t)256) + (((int64_t)((int)blockIdx.x)) * ((int64_t)aligned_stride))) + ((int64_t)((int)threadIdx.x)))] = pool[q_index_f[i_4]];
    }
  }
}

