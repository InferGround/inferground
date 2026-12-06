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

extern "C" __global__ void _gather_kernel(const int64_t* INDEX, const float* X, float* Y, int m, int n);
extern "C" __global__ void __launch_bounds__(256, 1) _gather_kernel(const int64_t* INDEX, const float* X, float* Y, int m, int n) {
  int64_t index[2];
  float values[16];
  cudaGridDependencySynchronize();
  for (int m_buf_i = 0; m_buf_i < 4; ++m_buf_i) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      int64_t condval;
      if ((((((((int)blockIdx.x) * 64) + (m_buf_i * 16)) + (i * 8)) + (((int)threadIdx.x) >> 5)) < m)) {
        condval = INDEX[((((((int64_t)((int)blockIdx.x)) * (int64_t)64) + (((int64_t)m_buf_i) * (int64_t)16)) + (((int64_t)i) * (int64_t)8)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5))];
      } else {
        condval = (int64_t)0;
      }
      index[i] = condval;
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      float X_local_cast[8];
      float broadcast_var = 0x0p+0f/*0.000000e+00*/;
      ulonglong4 condval_1;
      if ((((int64_t)0 <= index[i_1]) && (index[i_1] < ((int64_t)n)))) {
        condval_1 = tl::load_global_256(&(*(ulonglong4*)(X + ((index[i_1] * (int64_t)256) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)8)))));
      } else {
        condval_1 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(X_local_cast + 0) = condval_1;
      for (int vec = 0; vec < 4; ++vec) {
        if (((int64_t)0 <= index[i_1]) && (index[i_1] < ((int64_t)n))) {
          *(float2*)(values + ((i_1 * 8) + (vec * 2))) = *(float2*)(X_local_cast + (vec * 2));
        } else {
          float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
          *(float2*)(values + ((i_1 * 8) + (vec * 2))) = make_float2(broadcast_var_1, broadcast_var_1);
        }
      }
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      if (((((((int)blockIdx.x) * 64) + (m_buf_i * 16)) + (i_2 * 8)) + (((int)threadIdx.x) >> 5)) < m) {
        tl::store_global_256(&(*(ulonglong4*)(Y + ((((((int64_t)((int)blockIdx.x)) * (int64_t)16384) + (((int64_t)m_buf_i) * (int64_t)4096)) + (((int64_t)i_2) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))), *(ulonglong4*)(values + (i_2 * 8)));
      }
    }
  }
}

