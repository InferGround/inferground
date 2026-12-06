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

extern "C" __global__ void _gather_kernel(const int* INDEX, const bfloat16_t* X, bfloat16_t* Y, int m, int n);
extern "C" __global__ void __launch_bounds__(256, 1) _gather_kernel(const int* INDEX, const bfloat16_t* X, bfloat16_t* Y, int m, int n) {
  int index[1];
  bfloat16_t values[8];
  cudaGridDependencySynchronize();
  int condval;
  if ((((((int)blockIdx.x) * 16) + (((int)threadIdx.x) >> 4)) < m)) {
    condval = INDEX[((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)((int)threadIdx.x)) >> (int64_t)4))];
  } else {
    condval = 0;
  }
  index[0] = condval;
  if ((0 <= index[0]) && (index[0] < n)) {
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    uint4 condval_1;
    if ((0 <= index[0])) {
      condval_1 = *(uint4*)(X + ((((int64_t)index[(int64_t)0]) * (int64_t)128) + ((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)8)));
    } else {
      condval_1 = make_uint4(__pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var));
    }
    *(uint4*)(values + 0) = condval_1;
  } else {
    bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    *(uint4*)(values + 0) = make_uint4(__pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1));
  }
  if (((((int)blockIdx.x) * 16) + (((int)threadIdx.x) >> 4)) < m) {
    *(uint4*)(Y + ((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))) = *(uint4*)(values + 0);
  }
}

