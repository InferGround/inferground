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

extern "C" __global__ void _kv_index_cat_kernel(const int* kv_ca_index, int* kv_ca_index_out, const int* kv_index, int* kv_index_out, int total_k, int total_k_swa, int total_q);
extern "C" __global__ void __launch_bounds__(128, 1) _kv_index_cat_kernel(const int* kv_ca_index, int* kv_ca_index_out, const int* kv_index, int* kv_index_out, int total_k, int total_k_swa, int total_q) {
  int L[4];
  int R[4];
  cudaGridDependencySynchronize();
  int broadcast_var = 0;
  int4 condval;
  if ((((((int)blockIdx.x) * 4) + (((int)threadIdx.x) >> 5)) < total_q)) {
    condval = *(int4*)(kv_index + ((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)));
  } else {
    condval = make_int4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  *(int4*)(L + 0) = condval;
  int broadcast_var_1 = 0;
  int4 condval_1;
  if ((((((int)blockIdx.x) * 4) + (((int)threadIdx.x) >> 5)) < total_q)) {
    condval_1 = *(int4*)(kv_ca_index + ((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)));
  } else {
    condval_1 = make_int4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
  }
  *(int4*)(R + 0) = condval_1;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (R[i] != -1) {
      R[i] = ((R[i] + total_k) + total_k_swa);
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
  if (((((int)blockIdx.x) * 4) + (((int)threadIdx.x) >> 5)) < total_q) {
    *(int4*)(kv_index_out + ((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(int4*)(L + 0);
    *(int4*)(kv_ca_index_out + ((((int64_t)((int)blockIdx.x)) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(int4*)(R + 0);
  }
}

