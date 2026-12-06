#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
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
  int L[16];
  int R[16];
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int broadcast_var = 0;
    longlong4 condval;
    if (((((((int)blockIdx.x) * 4) + (i * 2)) + (((int)threadIdx.x) >> 6)) < total_q)) {
      condval = tl::load_global_256(&(*(longlong4*)(kv_index + (((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + (((int64_t)i) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))));
    } else {
      condval = make_longlong4((long long)(((unsigned long long)(unsigned int)(broadcast_var)) | ((unsigned long long)(unsigned int)(broadcast_var) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var)) | ((unsigned long long)(unsigned int)(broadcast_var) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var)) | ((unsigned long long)(unsigned int)(broadcast_var) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var)) | ((unsigned long long)(unsigned int)(broadcast_var) << 32)));
    }
    *(longlong4*)(L + (i * 8)) = condval;
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if ((((((int)blockIdx.x) * 4) + (i_1 * 2)) + (((int)threadIdx.x) >> 6)) < total_q) {
      tl::store_global_256(&(*(longlong4*)(kv_index_out + ((((((int64_t)((int)blockIdx.x)) * (int64_t)2560) + (((int64_t)i_1) * (int64_t)1280)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)640)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8)))), *(longlong4*)(L + (i_1 * 8)));
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    int broadcast_var_1 = 0;
    longlong4 condval_1;
    if (((((((int)blockIdx.x) * 4) + (i_2 * 2)) + (((int)threadIdx.x) >> 6)) < total_q)) {
      condval_1 = tl::load_global_256(&(*(longlong4*)(kv_ca_index + (((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + (((int64_t)i_2) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))));
    } else {
      condval_1 = make_longlong4((long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)));
    }
    *(longlong4*)(R + (i_2 * 8)) = condval_1;
  }
  #pragma unroll
  for (int i_3 = 0; i_3 < 16; ++i_3) {
    if (R[i_3] != -1) {
      R[i_3] = ((R[i_3] + total_k) + total_k_swa);
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
  #pragma unroll
  for (int i_4 = 0; i_4 < 2; ++i_4) {
    if ((((((int)blockIdx.x) * 4) + (i_4 * 2)) + (((int)threadIdx.x) >> 6)) < total_q) {
      tl::store_global_256(&(*(longlong4*)(kv_ca_index_out + ((((((int64_t)((int)blockIdx.x)) * (int64_t)2560) + (((int64_t)i_4) * (int64_t)1280)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)640)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8)))), *(longlong4*)(R + (i_4 * 8)));
    }
  }
}

