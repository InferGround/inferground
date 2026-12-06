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

extern "C" __global__ void mhc_sinkhorn_fwd_cuda_kernel(const float* __restrict__ comb_res_mix, float* __restrict__ comb_res_mix_out, int num_tokens);
extern "C" __global__ void __launch_bounds__(128, 1) mhc_sinkhorn_fwd_cuda_kernel(const float* __restrict__ comb_res_mix, float* __restrict__ comb_res_mix_out, int num_tokens) {
  float comb_frag[1];
  float row_max[1];
  float row_sum[1];
  float col_sum[1];
  float condval;
  if ((((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 4)) < num_tokens)) {
    condval = comb_res_mix[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
  } else {
    condval = 0x0p+0f/*0.000000e+00*/;
  }
  comb_frag[0] = condval;
  row_max[0] = -CUDART_INF_F;
  row_max[0] = max(row_max[0], comb_frag[0]);
  row_max[0] = tl::AllReduce<tl::MaxOp, 4, 1, 0, tl::NamedBarrier<128>>::run(row_max[0]);
  comb_frag[0] = expf((comb_frag[0] - row_max[0]));
  row_sum[0] = 0x0p+0f/*0.000000e+00*/;
  row_sum[0] = (row_sum[0] + comb_frag[0]);
  row_sum[0] = tl::AllReduce<tl::SumOp, 4, 1, 0, tl::NamedBarrier<128>>::run(row_sum[0]);
  comb_frag[0] = ((comb_frag[0] / row_sum[0]) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/);
  col_sum[0] = 0x0p+0f/*0.000000e+00*/;
  col_sum[0] = (col_sum[0] + comb_frag[0]);
  col_sum[0] = tl::AllReduce<tl::SumOp, 16, 4, 0, tl::NamedBarrier<128>>::run(col_sum[0]);
  comb_frag[0] = (comb_frag[0] / (col_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  for (int __1 = 0; __1 < 19; ++__1) {
    row_sum[0] = 0x0p+0f/*0.000000e+00*/;
    row_sum[0] = (row_sum[0] + comb_frag[0]);
    row_sum[0] = tl::AllReduce<tl::SumOp, 4, 1, 0, tl::NamedBarrier<128>>::run(row_sum[0]);
    comb_frag[0] = (comb_frag[0] / (row_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
    col_sum[0] = 0x0p+0f/*0.000000e+00*/;
    col_sum[0] = (col_sum[0] + comb_frag[0]);
    col_sum[0] = tl::AllReduce<tl::SumOp, 16, 4, 0, tl::NamedBarrier<128>>::run(col_sum[0]);
    comb_frag[0] = (comb_frag[0] / (col_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  }
  if (((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 4)) < num_tokens) {
    comb_res_mix_out[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = comb_frag[0];
  }
}

