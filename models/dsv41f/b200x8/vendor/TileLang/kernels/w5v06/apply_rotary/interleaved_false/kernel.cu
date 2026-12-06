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

extern "C" __global__ void _rope_kernel_kernel(const float* __restrict__ cos_sin_cache, bfloat16_t* __restrict__ x, int seqlen, int seqlen_offsets, int seqlen_ro);
extern "C" __global__ void __launch_bounds__(32, 1) _rope_kernel_kernel(const float* __restrict__ cos_sin_cache, bfloat16_t* __restrict__ x, int seqlen, int seqlen_offsets, int seqlen_ro) {
  int position = 0;
  float cos_sin_local[8];
  bfloat16_t first_local[16];
  bfloat16_t second_local[16];
  position = seqlen_offsets;
  position = (position + ((int)blockIdx.x));
  float broadcast_var = 0x0p+0f/*0.000000e+00*/;
  float4 condval;
  if (((0 <= position) && (position < seqlen_ro))) {
    condval = *(float4*)(cos_sin_cache + ((((int64_t)position) * (int64_t)64) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)));
  } else {
    condval = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  *(float4*)(cos_sin_local + 0) = condval;
  float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
  float4 condval_1;
  if (((0 <= position) && (position < seqlen_ro))) {
    condval_1 = *(float4*)(cos_sin_cache + (((((int64_t)position) * (int64_t)64) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)) + (int64_t)32));
  } else {
    condval_1 = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
  }
  *(float4*)(cos_sin_local + 4) = condval_1;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    *(uint2*)(first_local + (i * 4)) = *(uint2*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)3) * (int64_t)256)) + (((int64_t)i) * (int64_t)64)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)));
    *(uint2*)(second_local + (i * 4)) = *(uint2*)(x + (((((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)3) * (int64_t)256)) + (((int64_t)i) * (int64_t)64)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)) + (int64_t)32));
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float first = ((float)first_local[((i_1 * 4) + j)]);
      float second = ((float)second_local[((i_1 * 4) + j)]);
      float cosine = cos_sin_local[j];
      float sine = cos_sin_local[(j + 4)];
      first_local[((i_1 * 4) + j)] = ((bfloat16_t)__fmaf_rn(first, cosine, ((second * sine) * -0x1p+0f/*-1.000000e+00*/)));
      second_local[((i_1 * 4) + j)] = ((bfloat16_t)__fmaf_rn(first, sine, (second * cosine)));
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 4; ++i_2) {
    *(uint2*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)3) * (int64_t)256)) + (((int64_t)i_2) * (int64_t)64)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4))) = *(uint2*)(first_local + (i_2 * 4));
    *(uint2*)(x + (((((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)3) * (int64_t)256)) + (((int64_t)i_2) * (int64_t)64)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)) + (int64_t)32)) = *(uint2*)(second_local + (i_2 * 4));
  }
}

