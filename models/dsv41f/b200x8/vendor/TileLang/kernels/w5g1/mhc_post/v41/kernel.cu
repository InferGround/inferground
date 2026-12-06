#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy.h>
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

extern "C" __global__ void mhc_post_fwd_cuda_kernel(const float* __restrict__ a, const bfloat16_t* __restrict__ b, const float* __restrict__ c, const bfloat16_t* __restrict__ d, bfloat16_t* __restrict__ x, int n);
extern "C" __global__ void __launch_bounds__(128, 1) mhc_post_fwd_cuda_kernel(const float* __restrict__ a, const bfloat16_t* __restrict__ b, const float* __restrict__ c, const bfloat16_t* __restrict__ d, bfloat16_t* __restrict__ x, int n) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* b_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* d_shared = ((void*)((char*)buf_dyn_shmem + 16384));
  float a_frag[16];
  float c_frag[4];
  float x_local = 0x0p+0f/*0.000000e+00*/;
  bfloat16_t x_frag[32];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(ulonglong4*)(a_frag + (i * 8)) = tl::load_global_256(&(*(ulonglong4*)(a + ((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)))));
  }
  *(float4*)(c_frag + 0) = *(float4*)(c + (((int64_t)((int)blockIdx.x)) * (int64_t)4));
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    tl::cp_async_gs<16>((&(((bfloat16_t*)b_shared)[((i_1 * 1024) + (((int)threadIdx.x) * 8))])), (&(b[(((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_1) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))])));
  }
  tl::cp_async_gs<16>((&(((bfloat16_t*)d_shared)[(((int)threadIdx.x) * 8)])), (&(d[((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))])));
  tl::cp_async_commit();
  #pragma unroll
  for (int i_2 = 0; i_2 < 4; ++i_2) {
    tl::cp_async_gs<16>((&(((bfloat16_t*)b_shared)[(((i_2 * 1024) + (((int)threadIdx.x) * 8)) + 4096)])), (&(b[((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_2) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)1024)])));
  }
  tl::cp_async_gs<16>((&(((bfloat16_t*)d_shared)[((((int)threadIdx.x) * 8) + 1024)])), (&(d[(((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)1024)])));
  tl::cp_async_commit();
  for (int i0_h = 0; i0_h < 3; ++i0_h) {
    tl::cp_async_wait<1>();
    __syncthreads();
    #pragma unroll
    for (int i_3 = 0; i_3 < 32; ++i_3) {
      x_local = (c_frag[(i_3 >> 3)] * ((float)((bfloat16_t*)d_shared)[((((i0_h & 1) * 1024) + (((int)threadIdx.x) * 8)) + (i_3 & 7))]));
      #pragma unroll
      for (int i_mhci = 0; i_mhci < 4; ++i_mhci) {
        x_local = (x_local + (a_frag[((i_mhci * 4) + (i_3 >> 3))] * ((float)((bfloat16_t*)b_shared)[(((((i0_h & 1) * 4096) + (i_mhci * 1024)) + (((int)threadIdx.x) * 8)) + (i_3 & 7))])));
      }
      x_frag[i_3] = ((bfloat16_t)x_local);
    }
    __syncthreads();
    #pragma unroll
    for (int i_4 = 0; i_4 < 4; ++i_4) {
      tl::cp_async_gs<16>((&(((bfloat16_t*)b_shared)[((((i0_h & 1) * 4096) + (i_4 * 1024)) + (((int)threadIdx.x) * 8))])), (&(b[(((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_4) * (int64_t)5120)) + (((int64_t)i0_h) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)2048)])));
    }
    tl::cp_async_gs<16>((&(((bfloat16_t*)d_shared)[(((i0_h & 1) * 1024) + (((int)threadIdx.x) * 8))])), (&(d[((((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)i0_h) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)2048)])));
    tl::cp_async_commit();
    #pragma unroll
    for (int i_5 = 0; i_5 < 4; ++i_5) {
      *(uint4*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_5) * (int64_t)5120)) + (((int64_t)i0_h) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))) = *(uint4*)(x_frag + (i_5 * 8));
    }
  }
  tl::cp_async_wait<1>();
  __syncthreads();
  #pragma unroll
  for (int i_6 = 0; i_6 < 32; ++i_6) {
    x_local = (c_frag[(i_6 >> 3)] * ((float)((bfloat16_t*)d_shared)[(((((int)threadIdx.x) * 8) + (i_6 & 7)) + 1024)]));
    #pragma unroll
    for (int i_mhci_1 = 0; i_mhci_1 < 4; ++i_mhci_1) {
      x_local = (x_local + (a_frag[((i_mhci_1 * 4) + (i_6 >> 3))] * ((float)((bfloat16_t*)b_shared)[((((i_mhci_1 * 1024) + (((int)threadIdx.x) * 8)) + (i_6 & 7)) + 4096)])));
    }
    x_frag[i_6] = ((bfloat16_t)x_local);
  }
  #pragma unroll
  for (int i_7 = 0; i_7 < 4; ++i_7) {
    *(uint4*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_7) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)3072)) = *(uint4*)(x_frag + (i_7 * 8));
  }
  tl::cp_async_wait<0>();
  __syncthreads();
  #pragma unroll
  for (int i_8 = 0; i_8 < 32; ++i_8) {
    x_local = (c_frag[(i_8 >> 3)] * ((float)((bfloat16_t*)d_shared)[((((int)threadIdx.x) * 8) + (i_8 & 7))]));
    #pragma unroll
    for (int i_mhci_2 = 0; i_mhci_2 < 4; ++i_mhci_2) {
      x_local = (x_local + (a_frag[((i_mhci_2 * 4) + (i_8 >> 3))] * ((float)((bfloat16_t*)b_shared)[(((i_mhci_2 * 1024) + (((int)threadIdx.x) * 8)) + (i_8 & 7))])));
    }
    x_frag[i_8] = ((bfloat16_t)x_local);
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 4; ++i_9) {
    *(uint4*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_9) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)4096)) = *(uint4*)(x_frag + (i_9 * 8));
  }
}

