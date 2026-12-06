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

extern "C" __global__ void _apply_token_bitmask_by_step_inplace_kernel(const int* bitmask, const int* ftp, const int* indices, float* logits, int bitmask_rows, int bitmask_stride, int logits_rows, int logits_stride, int num_requests, int num_rows, int step);
extern "C" __global__ void __launch_bounds__(128, 1) _apply_token_bitmask_by_step_inplace_kernel(const int* bitmask, const int* ftp, const int* indices, float* logits, int bitmask_rows, int bitmask_stride, int logits_rows, int logits_stride, int num_requests, int num_rows, int step) {
  int logits_row = 0;
  float logits_smem[64];
  extern __shared__ __align__(1024) uint bitmask_smem[];
  cudaGridDependencySynchronize();
  int request_idx = indices[((int64_t)((int)blockIdx.y))];
  int condval;
  if (((request_idx < num_requests) && (0 <= request_idx))) {
    condval = ftp[((int64_t)request_idx)];
  } else {
    condval = 0;
  }
  logits_row = (condval + step);
  int condval_1;
  if (((request_idx + 1) < num_requests)) {
    int condval_2;
    if ((-1 <= request_idx)) {
      condval_2 = ftp[(((int64_t)request_idx) + (int64_t)1)];
    } else {
      condval_2 = 0;
    }
    condval_1 = condval_2;
  } else {
    condval_1 = logits_rows;
  }
  int end = condval_1;
  if (end <= logits_row) {
    return;
  }
  #pragma unroll
  for (int i = 0; i < 64; ++i) {
    float condval_3;
    if ((((i < 32) && (0 <= logits_row)) && (logits_row < logits_rows))) {
      condval_3 = logits[(((((int64_t)i) * (int64_t)128) + (((int64_t)logits_row) * ((int64_t)logits_stride))) + ((int64_t)((int)threadIdx.x)))];
    } else {
      condval_3 = 0x0p+0f/*0.000000e+00*/;
    }
    logits_smem[i] = condval_3;
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    uint condval_4;
    if ((i_1 < 1)) {
      int condval_5;
      if (((request_idx < bitmask_rows) && (0 <= request_idx))) {
        condval_5 = bitmask[(((((int64_t)i_1) * (int64_t)128) + (((int64_t)request_idx) * ((int64_t)bitmask_stride))) + ((int64_t)((int)threadIdx.x)))];
      } else {
        condval_5 = 0;
      }
      condval_4 = ((uint)condval_5);
    } else {
      condval_4 = (uint)0;
    }
    bitmask_smem[((i_1 * 128) + ((int)threadIdx.x))] = condval_4;
  }
  __syncthreads();
  #pragma unroll
  for (int i_2 = 0; i_2 < 64; ++i_2) {
    if ((bitmask_smem[((i_2 * 4) + (((int)threadIdx.x) >> 5))] & ((uint)(1 << (((int)threadIdx.x) & 31)))) == (uint)0) {
      logits_smem[i_2] = -CUDART_INF_F;
    }
  }
  if (0 <= logits_row) {
    #pragma unroll
    for (int i_3 = 0; i_3 < 64; ++i_3) {
      if (i_3 < 32) {
        if (logits_row < logits_rows) {
          logits[(((((int64_t)i_3) * (int64_t)128) + (((int64_t)logits_row) * ((int64_t)logits_stride))) + ((int64_t)((int)threadIdx.x)))] = logits_smem[i_3];
        }
      }
    }
  }
}

