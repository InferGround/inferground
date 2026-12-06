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

extern "C" __global__ void _compress_and_update_state_decode_kernel(const int* context_lens, bfloat16_t* kv_compressed, const float* latent, const float* score, const int* state_block_idx, float* state_cache, int64_t latent_stride0, int64_t score_stride0, int state_cache_size, int64_t state_cache_stride0, int total_q);
extern "C" __global__ void _compress_and_update_state_decode_kernel_1(const int* context_lens, bfloat16_t* kv_compressed, const int* state_block_idx, const float* state_cache, int state_cache_size, int64_t state_cache_stride0, int total_q);
extern "C" __global__ void __launch_bounds__(32, 1) _compress_and_update_state_decode_kernel(const int* context_lens, bfloat16_t* kv_compressed, const float* latent, const float* score, const int* state_block_idx, float* state_cache, int64_t latent_stride0, int64_t score_stride0, int state_cache_size, int64_t state_cache_stride0, int total_q) {
  float score_cache_frag[4];
  float latent_cache_frag[4];
  int state_idx = state_block_idx[((int64_t)((int)blockIdx.x))];
  int klen = context_lens[((int64_t)((int)blockIdx.x))];
  uint cache_pos = (((uint)(klen - 1)) % ((uint)state_cache_size));
  cudaGridDependencySynchronize();
  *(float4*)(score_cache_frag + 0) = *(float4*)(score + ((((int64_t)((int)threadIdx.x)) * (int64_t)4) + (((int64_t)((int)blockIdx.x)) * score_stride0)));
  *(float4*)(latent_cache_frag + 0) = *(float4*)(latent + ((((int64_t)((int)threadIdx.x)) * (int64_t)4) + (((int64_t)((int)blockIdx.x)) * latent_stride0)));
  *(float4*)(state_cache + (((((int64_t)((int)threadIdx.x)) * (int64_t)4) + (((int64_t)state_idx) * state_cache_stride0)) + ((int64_t)((((uint)(klen - 1)) % ((uint)state_cache_size)) * (uint)256)))) = *(float4*)(score_cache_frag + 0);
  *(float4*)(state_cache + ((((((int64_t)((int)threadIdx.x)) * (int64_t)4) + (((int64_t)state_idx) * state_cache_stride0)) + ((int64_t)((((uint)(klen - 1)) % ((uint)state_cache_size)) * (uint)256))) + (int64_t)128)) = *(float4*)(latent_cache_frag + 0);
  if (0 < (klen & 1)) {
    bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    *(uint2*)(kv_compressed + ((((int64_t)((int)blockIdx.x)) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = make_uint2(__pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var));
  }
}

extern "C" __global__ void __launch_bounds__(32, 1) _compress_and_update_state_decode_kernel_1(const int* context_lens, bfloat16_t* kv_compressed, const int* state_block_idx, const float* state_cache, int state_cache_size, int64_t state_cache_stride0, int total_q) {
  int block_start_pos_slot = 0;
  float score_frag[8];
  float latent_frag[8];
  float max_score[4];
  float sum_score[4];
  float result[4];
  int klen = context_lens[((int64_t)((int)blockIdx.x))];
  cudaGridDependencySynchronize();
  if (((klen + 1) & 1) == 1) {
    block_start_pos_slot = ((((klen - 1) >> 1) * 2) % state_cache_size);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      int _cache_idx = (block_start_pos_slot + i);
      *(float4*)(score_frag + (i * 4)) = *(float4*)(state_cache + (((((int64_t)((state_cache_size <= _cache_idx) ? (_cache_idx - state_cache_size) : _cache_idx)) * (int64_t)256) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)state_block_idx[((int64_t)((int)blockIdx.x))]) * state_cache_stride0)));
      *(float4*)(latent_frag + (i * 4)) = *(float4*)(state_cache + ((((((int64_t)((state_cache_size <= _cache_idx) ? (_cache_idx - state_cache_size) : _cache_idx)) * (int64_t)256) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)state_block_idx[((int64_t)((int)blockIdx.x))]) * state_cache_stride0)) + (int64_t)128));
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 4; ++i_1) {
      max_score[i_1] = -CUDART_INF_F;
      #pragma unroll
      for (int rv = 0; rv < 2; ++rv) {
        max_score[i_1] = max(max_score[i_1], score_frag[((rv * 4) + i_1)]);
      }
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      float4 __1;
      float4 __2;
        float4 v_ = *(float4*)(score_frag + (i_2 * 4));
        float4 v__1 = *(float4*)(max_score + 0);
        *(float2*)(&(__2.x)) = tl::sub2(*(float2*)(&(v_.x)), *(float2*)(&(v__1.x)));
        *(float2*)(&(__2.z)) = tl::sub2(*(float2*)(&(v_.z)), *(float2*)(&(v__1.z)));
      __1.x = expf(__2.x);
      __1.y = expf(__2.y);
      __1.z = expf(__2.z);
      __1.w = expf(__2.w);
      *(float4*)(score_frag + (i_2 * 4)) = __1;
    }
    #pragma unroll
    for (int i_3 = 0; i_3 < 4; ++i_3) {
      sum_score[i_3] = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int rv_1 = 0; rv_1 < 2; ++rv_1) {
        sum_score[i_3] = (sum_score[i_3] + score_frag[((rv_1 * 4) + i_3)]);
      }
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 2; ++i_4) {
      float4 __3;
        float4 v__2 = *(float4*)(score_frag + (i_4 * 4));
        float4 v__3 = *(float4*)(sum_score + 0);
        __3.x = (v__2.x/v__3.x);
        __3.y = (v__2.y/v__3.y);
        __3.z = (v__2.z/v__3.z);
        __3.w = (v__2.w/v__3.w);
      *(float4*)(score_frag + (i_4 * 4)) = __3;
    }
    #pragma unroll
    for (int i_5 = 0; i_5 < 2; ++i_5) {
      float4 __4;
        float4 v__4 = *(float4*)(latent_frag + (i_5 * 4));
        float4 v__5 = *(float4*)(score_frag + (i_5 * 4));
        *(float2*)(&(__4.x)) = tl::mul2(*(float2*)(&(v__4.x)), *(float2*)(&(v__5.x)));
        *(float2*)(&(__4.z)) = tl::mul2(*(float2*)(&(v__4.z)), *(float2*)(&(v__5.z)));
      *(float4*)(latent_frag + (i_5 * 4)) = __4;
    }
    #pragma unroll
    for (int i_6 = 0; i_6 < 4; ++i_6) {
      result[i_6] = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int rv_2 = 0; rv_2 < 2; ++rv_2) {
        result[i_6] = (result[i_6] + latent_frag[((rv_2 * 4) + i_6)]);
      }
    }
    {
      bfloat16_t kv_compressed_local_cast[4];
      uint2 __5;
      float4 v__6 = *(float4*)(result + 0);
      (reinterpret_cast<__nv_bfloat162*>(&__5))[0] = __float22bfloat162_rn(((float2*)(&v__6))[0]);
      (reinterpret_cast<__nv_bfloat162*>(&__5))[1] = __float22bfloat162_rn(((float2*)(&v__6))[1]);
      *(uint2*)(kv_compressed_local_cast + 0) = __5;
      *(uint2*)(kv_compressed + ((((int64_t)((int)blockIdx.x)) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(uint2*)(kv_compressed_local_cast + 0);
    }
  }
}

