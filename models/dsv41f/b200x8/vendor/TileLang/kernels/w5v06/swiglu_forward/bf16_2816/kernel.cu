
__device__ __forceinline__ int tk_prefetch_l2(const void* addr) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(__cvta_generic_to_global(addr)) : "memory");
    return 0;
}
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

extern "C" __global__ void swiglu_forward_and_per_token_cast_kernel_cuda_kernel(bfloat16_t* __restrict__ out, bfloat16_t* __restrict__ x, int num_expanded_tokens);
extern "C" __global__ void __launch_bounds__(1024, 1) swiglu_forward_and_per_token_cast_kernel_cuda_kernel(bfloat16_t* __restrict__ out, bfloat16_t* __restrict__ x, int num_expanded_tokens) {
  int64_t total_count = (int64_t)0;
  int token_id = 0;
  int counts_local[3];
  bfloat16_t xl_local[8];
  bfloat16_t xr_local[8];
  float xl_fp32_local[8];
  float xr_fp32_local[8];
  float x_local[8];
  float val_l = 0x0p+0f/*0.000000e+00*/;
  float val_r = 0x0p+0f/*0.000000e+00*/;
  bfloat16_t x_store_local[8];
  if (143 <= ((int)blockIdx.x)) {
    return;
  }
  total_count = (int64_t)0;
  token_id = (((((int)blockIdx.x) / 11) * 32) + (((int)threadIdx.x) >> 5));
  #pragma unroll
  for (int i = 0; i < 3; ++i) {
    counts_local[i] = 0;
  }
  for (int k = 0; k < num_expanded_tokens; ++k) {
    if (num_expanded_tokens <= token_id) {
      break;
    }
    *(uint4*)(xl_local + 0) = *(uint4*)(x + (((((int64_t)token_id) * (int64_t)5632) + ((((int64_t)((int)blockIdx.x)) % (int64_t)11) * (int64_t)256)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)8)));
    *(uint4*)(xr_local + 0) = *(uint4*)(x + ((((((int64_t)token_id) * (int64_t)5632) + ((((int64_t)((int)blockIdx.x)) % (int64_t)11) * (int64_t)256)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)8)) + (int64_t)2816));
    for (int j = 0; j < 2; ++j) {
      float4 __1;
      uint2 v_ = *(uint2*)(xl_local + (j * 4));
      ((float2*)(&__1))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
      ((float2*)(&__1))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
      *(float4*)(xl_fp32_local + (j * 4)) = __1;
      float4 __2;
      uint2 v__1 = *(uint2*)(xr_local + (j * 4));
      ((float2*)(&__2))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__1))[0]);
      ((float2*)(&__2))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__1))[1]);
      *(float4*)(xr_fp32_local + (j * 4)) = __2;
    }
    int next_token = (token_id + 416);
    if ((0 <= next_token) && (next_token < num_expanded_tokens)) {
      if ((((int)threadIdx.x) % 8) == 0) {
        tk_prefetch_l2((&(x[(((((int64_t)next_token) * (int64_t)5632) + ((((int64_t)((int)blockIdx.x)) % (int64_t)11) * (int64_t)256)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)8))])));
        tk_prefetch_l2((&(x[((((((int64_t)next_token) * (int64_t)5632) + ((((int64_t)((int)blockIdx.x)) % (int64_t)11) * (int64_t)256)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)8)) + (int64_t)2816)])));
      }
    }
    #pragma unroll
    for (int j_1 = 0; j_1 < 8; ++j_1) {
      val_l = xl_fp32_local[j_1];
      val_r = xr_fp32_local[j_1];
      float val = ((val_l / (0x1p+0f/*1.000000e+00*/ + expf((val_l * -0x1p+0f/*-1.000000e+00*/)))) * val_r);
      x_local[j_1] = val;
    }
    for (int j_2 = 0; j_2 < 2; ++j_2) {
      uint2 __3;
      float4 v__2 = *(float4*)(x_local + (j_2 * 4));
      (reinterpret_cast<__nv_bfloat162*>(&__3))[0] = __float22bfloat162_rn(((float2*)(&v__2))[0]);
      (reinterpret_cast<__nv_bfloat162*>(&__3))[1] = __float22bfloat162_rn(((float2*)(&v__2))[1]);
      *(uint2*)(x_store_local + (j_2 * 4)) = __3;
    }
    *(uint4*)(out + (((((int64_t)token_id) * (int64_t)2816) + ((((int64_t)((int)blockIdx.x)) % (int64_t)11) * (int64_t)256)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)8))) = *(uint4*)(x_store_local + 0);
    token_id = (token_id + 416);
  }
}

