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

extern "C" __global__ void _confidence_head_fused_kernel(float* __restrict__ out, const bfloat16_t* __restrict__ weight, const bfloat16_t* __restrict__ x0, const bfloat16_t* __restrict__ x1, int hidden_stride, int n, int out_stride, float temp);
extern "C" __global__ void __launch_bounds__(128, 1) _confidence_head_fused_kernel(float* __restrict__ out, const bfloat16_t* __restrict__ weight, const bfloat16_t* __restrict__ x0, const bfloat16_t* __restrict__ x1, int hidden_stride, int n, int out_stride, float temp) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  float sum_frag[1];
  float acc_frag[8];
  bfloat16_t w_frag[8];
  bfloat16_t x_frag[8];
  float2 sum_frag_clear_pack[1];
  float sum_frag_clear[1];
  float acc_frag_1[1];
  bfloat16_t w_frag_1[1];
  bfloat16_t x_frag_1[1];
  float sum_frag_clear_1[1];
  if (((int)threadIdx.x) < 1) {
    sum_frag[0] = 0x0p+0f/*0.000000e+00*/;
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(acc_frag + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    *(uint4*)(w_frag + 0) = *(uint4*)(weight + ((i_1 * 1024) + (((int)threadIdx.x) * 8)));
    *(uint4*)(x_frag + 0) = *(uint4*)(x0 + (((((int64_t)i_1) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)hidden_stride))));
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      float4 __1;
        float4 __2;
        uint2 v_ = *(uint2*)(x_frag + (i_2 * 4));
        ((float2*)(&__2))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
        ((float2*)(&__2))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
        float4 __3;
        uint2 v__1 = *(uint2*)(w_frag + (i_2 * 4));
        ((float2*)(&__3))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__1))[0]);
        ((float2*)(&__3))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__1))[1]);
        float4 v__2 = *(float4*)(acc_frag + (i_2 * 4));
        *(float2*)(&(__1.x)) = tl::fma2(*(float2*)(&(__2.x)), *(float2*)(&(__3.x)), *(float2*)(&(v__2.x)));
        *(float2*)(&(__1.z)) = tl::fma2(*(float2*)(&(__2.z)), *(float2*)(&(__3.z)), *(float2*)(&(v__2.z)));
      *(float4*)(acc_frag + (i_2 * 4)) = __1;
    }
  }
  float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
  sum_frag_clear_pack[0] = make_float2(broadcast_var_1, broadcast_var_1);
  #pragma unroll
  for (int rv = 0; rv < 4; ++rv) {
    sum_frag_clear_pack[0] = tl::add2(sum_frag_clear_pack[0], *(float2*)(acc_frag + (rv * 2)));
  }
  sum_frag_clear[0] = ((sum_frag_clear_pack[0]).x + (sum_frag_clear_pack[0]).y);
  sum_frag_clear[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(sum_frag_clear[0], (&(((float*)workspace_1)[0])));
  sum_frag[0] = (sum_frag[0] + sum_frag_clear[0]);
  acc_frag_1[0] = 0x0p+0f/*0.000000e+00*/;
  w_frag_1[0] = weight[((((int)threadIdx.x) & 63) + 2048)];
  x_frag_1[0] = x1[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + (((int64_t)((int)threadIdx.x)) & (int64_t)63))];
  acc_frag_1[0] = (acc_frag_1[0] + (((float)x_frag_1[0]) * ((float)w_frag_1[0])));
  sum_frag_clear_1[0] = 0x0p+0f/*0.000000e+00*/;
  sum_frag_clear_1[0] = (sum_frag_clear_1[0] + acc_frag_1[0]);
  __syncthreads();
  sum_frag_clear_1[0] = tl::AllReduce<tl::SumOp, 64, 1, 0, tl::NamedBarrier<128>>::run(sum_frag_clear_1[0], (&(((float*)workspace)[0])));
  sum_frag[0] = (sum_frag[0] + sum_frag_clear_1[0]);
  if (((int)threadIdx.x) == 0) {
    out[(((int64_t)((int)blockIdx.x)) * ((int64_t)out_stride))] = (0x1p+0f/*1.000000e+00*/ / (0x1p+0f/*1.000000e+00*/ + expf((min(max((sum_frag[0] / temp), -0x1.ep+5f/*-6.000000e+01*/), 0x1.ep+5f/*6.000000e+01*/) * -0x1p+0f/*-1.000000e+00*/))));
  }
}

