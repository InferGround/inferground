#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <curand_kernel.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _random_sampling_kernel(int* out, const float* probs, const int* sample_positions, const uint64_t* seq_seeds, int num_tokens, int probs_stride);
extern "C" __global__ void __launch_bounds__(128, 1) _random_sampling_kernel(int* out, const float* probs, const int* sample_positions, const uint64_t* seq_seeds, int num_tokens, int probs_stride) {
  curandStatePhilox4_32_10_t __random_generator_state;
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* segments = ((void*)((char*)buf_dyn_shmem + 0));
  void* rt_s = ((void*)((char*)buf_dyn_shmem + 16384));
  void* offset_s = ((void*)((char*)buf_dyn_shmem + 16400));
  void* slot_probs = ((void*)((char*)buf_dyn_shmem + 16400));
  void* totals = ((void*)((char*)buf_dyn_shmem + 16400));
  void* r_s = ((void*)((char*)buf_dyn_shmem + 16416));
  void* sel_s = ((void*)((char*)buf_dyn_shmem + 16416));
  void* slot_cdf = ((void*)((char*)buf_dyn_shmem + 16432));
  uint acc_frag[32];
  float pf[32];
  uint total = (uint)0;
  uint limit = (uint)0;
  uint rnd = (uint)0;
  uint r = (uint)0;
  int slot = 0;
  int result = 0;
  int offset = 0;
  uint r2 = (uint)0;
  int result_1 = 0;
  int idx = 0;
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint broadcast_var = (uint)0;
    *(uint4*)(acc_frag + (i * 4)) = make_uint4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll 4
  for (int chunk = 0; chunk < 1; ++chunk) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 4; ++i_1) {
      *(ulonglong4*)(pf + (i_1 * 8)) = tl::load_global_256(&(*(ulonglong4*)(probs + (((((int64_t)i_1) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)probs_stride))))));
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 8; ++i_2) {
      float broadcast_var_1 = 0x1p+31f/*2.147484e+09*/;
      uint4 __1;
        uint4 v_ = *(uint4*)(acc_frag + (i_2 * 4));
        uint4 __2;
        float4 __3;
          float4 v__1 = *(float4*)(pf + (i_2 * 4));
          float4 v__2 = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
          *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__1.x)), *(float2*)(&(v__2.x)));
          *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__1.z)), *(float2*)(&(v__2.z)));
        __2.x = (uint)(__3.x);
        __2.y = (uint)(__3.y);
        __2.z = (uint)(__3.z);
        __2.w = (uint)(__3.w);
        __1.x = (v_.x+__2.x);
        __1.y = (v_.y+__2.y);
        __1.z = (v_.z+__2.z);
        __1.w = (v_.w+__2.w);
      *(uint4*)(acc_frag + (i_2 * 4)) = __1;
    }
  }
  int seq = ((sample_positions[((int64_t)((int)blockIdx.x))] * 3) + 1);
  uint64_t seed = seq_seeds[((int64_t)((int)blockIdx.x))];
  curand_init(seed, seq, 0, &__random_generator_state);
  #pragma unroll
  for (int i_3 = 0; i_3 < 8; ++i_3) {
    *(uint4*)(((uint*)segments) + ((((i_3 >> 1) * 1024) + (((int)threadIdx.x) * 8)) + ((i_3 & 1) * 4))) = *(uint4*)(acc_frag + (i_3 * 4));
  }
  __syncthreads();
  tl::CumSum2D<128, 1, false>::run((&(((uint*)segments)[0])), (&(((uint*)segments)[0])), 4, 1024, 1024, 1024);
  __syncthreads();
  if (((int)threadIdx.x) < 4) {
    ((uint*)totals)[((int)threadIdx.x)] = ((uint*)segments)[((((int)threadIdx.x) * 1024) + 1023)];
  }
  __syncthreads();
  tl::CumSum1D<128, false>::run((&(((uint*)totals)[0])), (&(((uint*)totals)[0])), 4);
  __syncthreads();
  #pragma unroll
  for (int i_4 = 0; i_4 < 8; ++i_4) {
    for (int vec_s = 0; vec_s < 4; ++vec_s) {
      if (1023 < (((i_4 * 512) + (((int)threadIdx.x) * 4)) + vec_s)) {
        ((uint*)segments)[(((i_4 * 512) + (((int)threadIdx.x) * 4)) + vec_s)] = (((uint*)segments)[(((i_4 * 512) + (((int)threadIdx.x) * 4)) + vec_s)] + ((uint*)totals)[((i_4 >> 1) - 1)]);
      }
    }
  }
  __syncthreads();
  if (((int)threadIdx.x) < 1) {
    ((int*)offset_s)[0] = 0;
  }
  ((uint*)rt_s)[0] = (uint)0;
  ((uint*)rt_s)[1] = ((uint*)segments)[4095];
  bool condition = ((uint)0 < ((uint*)rt_s)[1]);
  device_assert_with_msg(condition, "Cannot sample from an all-zero tensor.\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/random_sampling.py:249 in _random_sampling\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/random_sampling.py:125 in sample_offset\n");
  __syncthreads();
  if (((int)threadIdx.x) == 0) {
    total = ((uint*)rt_s)[1];
    limit = (((~(uint)0) / total) * total);
    rnd = limit;
    while (1) {
      if (!((limit <= rnd))) { break; }
      rnd = curand(&__random_generator_state);
    }
    ((uint*)r_s)[0] = (rnd % total);
  }
  __syncthreads();
  r = ((uint*)r_s)[0];
  slot = 0;
  #pragma unroll
  for (int level = 0; level < 5; ++level) {
    int probe = ((((slot * 128) + ((1 << (4 - level)) * 128)) + ((int)threadIdx.x)) - 128);
    if (((uint*)segments)[((int64_t)probe)] <= r) {
      slot = (slot + (1 << (4 - level)));
    }
  }
  int k = ((slot * 128) + ((int)threadIdx.x));
  uint condval;
  if ((0 < k)) {
    condval = ((uint*)segments)[(((int64_t)k) - (int64_t)1)];
  } else {
    condval = (uint)0;
  }
  uint prev = condval;
  __syncthreads();
  if ((prev <= r) && (r < ((uint*)segments)[((int64_t)k)])) {
    ((int*)offset_s)[0] = k;
  }
  __syncthreads();
  if ((prev <= r) && (r < ((uint*)segments)[((int64_t)k)])) {
    ((uint*)rt_s)[0] = (r - prev);
  }
  result = ((int*)offset_s)[0];
  offset = result;
  __syncthreads();
  if (((int)threadIdx.x) < 1) {
    int col = offset;
    float condval_1;
    if (((col < 4096)) && ((0 <= col))) {
      condval_1 = probs[((((int64_t)((int)blockIdx.x)) * ((int64_t)probs_stride)) + ((int64_t)col))];
    } else if ((col < 4096)) {
      condval_1 = 0x0p+0f/*0.000000e+00*/;
    }
    ((float*)slot_probs)[0] = ((col < 4096) ? condval_1 : 0x0p+0f/*0.000000e+00*/);
  }
  int offset_1 = offset;
  if (((int)threadIdx.x) < 1) {
    ((int*)sel_s)[0] = 0;
  }
  r2 = ((uint*)rt_s)[0];
  if (((int)threadIdx.x) < 1) {
    uint condval_2;
    if ((offset_1 < 4096)) {
      condval_2 = ((uint)(((float*)slot_probs)[0] * 0x1p+31f/*2.147484e+09*/));
    } else {
      condval_2 = (uint)0;
    }
    ((uint*)slot_cdf)[0] = condval_2;
  }
  __syncthreads();
  tl::CumSum1D<128, false>::run((&(((uint*)slot_cdf)[0])), (&(((uint*)slot_cdf)[0])), 1);
  __syncthreads();
  if (((int)threadIdx.x) < 1) {
    uint cum = ((uint*)slot_cdf)[0];
    if (((offset_1 < 4096) && ((uint)0 <= r2)) && (r2 < cum)) {
      ((int*)sel_s)[0] = offset_1;
    }
  }
  __syncthreads();
  result_1 = ((int*)sel_s)[0];
  idx = result_1;
  if (((int)threadIdx.x) == 0) {
    out[((int64_t)((int)blockIdx.x))] = idx;
  }
}

