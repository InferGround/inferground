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

extern "C" __global__ void mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel(float* __restrict__ out, float* __restrict__ out_mul, const float* __restrict__ out_mul_splitted, float* __restrict__ sqrsum, const float* __restrict__ sqrsum_splitted, int num_tokens);
extern "C" __global__ void __launch_bounds__(32, 1) mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel(float* __restrict__ out, float* __restrict__ out_mul, const float* __restrict__ out_mul_splitted, float* __restrict__ sqrsum, const float* __restrict__ sqrsum_splitted, int num_tokens) {
  float out_l[1];
  float rms[1];
  float out_l0[1];
  if (((int)threadIdx.x) < 24) {
    out_l[0] = 0x0p+0f/*0.000000e+00*/;
  }
  rms[0] = 0x0p+0f/*0.000000e+00*/;
  for (int i_split = 0; i_split < 16; ++i_split) {
    rms[0] = (rms[0] + sqrsum_splitted[((((int64_t)i_split) * ((int64_t)num_tokens)) + ((int64_t)((int)blockIdx.x)))]);
  }
  if (((int)threadIdx.x) == 0) {
    sqrsum[((int64_t)((int)blockIdx.x))] = rms[0];
  }
  rms[0] = rsqrtf(((rms[0] / 0x1.4p+14f/*2.048000e+04*/) + 0x1.79ca10c924223p-67f/*1.000000e-20*/));
  if (((int)threadIdx.x) < 24) {
    out_l0[0] = 0x0p+0f/*0.000000e+00*/;
    for (int i_split_1 = 0; i_split_1 < 16; ++i_split_1) {
      out_l0[0] = (out_l0[0] + out_mul_splitted[(((((int64_t)((int)blockIdx.x)) * (int64_t)24) + ((((int64_t)i_split_1) * ((int64_t)num_tokens)) * (int64_t)24)) + ((int64_t)((int)threadIdx.x)))]);
    }
    out_l[0] = (out_l[0] + (out_l0[0] * rms[0]));
    out_mul[((((int64_t)((int)blockIdx.x)) * (int64_t)24) + ((int64_t)((int)threadIdx.x)))] = out_l0[0];
    out[((((int64_t)((int)blockIdx.x)) * (int64_t)24) + ((int64_t)((int)threadIdx.x)))] = out_l[0];
  }
}

