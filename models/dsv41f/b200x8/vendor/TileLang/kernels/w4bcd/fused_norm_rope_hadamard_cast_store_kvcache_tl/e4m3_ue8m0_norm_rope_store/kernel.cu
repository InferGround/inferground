#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _fused_norm_rope_hadamard_cast_store_kvcache_kernel(fp8_e4_t* cache_quant, uchar* cache_sf, const float* cos, bfloat16_t* out_bf16, const int* positions, const float* sin, const int* slot_mapping, const bfloat16_t* weight, const bfloat16_t* x, int cos_sin_stride, int n, int num_blocks, int stride_cache_quant, int stride_cache_sf, int stride_cache_sf_block, int x_stride_n);
extern "C" __global__ void __launch_bounds__(128, 1) _fused_norm_rope_hadamard_cast_store_kvcache_kernel(fp8_e4_t* cache_quant, uchar* cache_sf, const float* cos_1, bfloat16_t* out_bf16, const int* positions, const float* sin_1, const int* slot_mapping, const bfloat16_t* weight, const bfloat16_t* x, int cos_sin_stride, int n, int num_blocks, int stride_cache_quant, int stride_cache_sf, int stride_cache_sf_block, int x_stride_n) {
  bfloat16_t x_bf16_local[32];
  bfloat16_t weight_local[16];
  float x_fp32_local[32];
  float rstd_local[2];
  float partial = 0x0p+0f/*0.000000e+00*/;
  float norm_sq_local[16];
  float partial_local[2];
  extern __shared__ __align__(1024) bfloat16_t rope_shared[];
  float scale_f32_local[2];
  float partial_float = 0x0p+0f/*0.000000e+00*/;
  bfloat16_t pair_max_local[2];
  float sf_f32_local[2];
  uchar sf_u8_local[2];
  fp8_e4_t quant_local[32];
  bfloat16_t scale_bf16_local[2];
  int slot = 0;
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int chunk = 0; chunk < 2; ++chunk) {
    if ((((((int)blockIdx.x) * 8) + (chunk * 4)) + (((int)threadIdx.x) >> 5)) < n) {
      *(ulonglong4*)(x_bf16_local + (chunk * 16)) = tl::load_global_256(&(*(ulonglong4*)(x + (((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)16) + ((((((int64_t)((int)blockIdx.x)) * (int64_t)8) + (((int64_t)chunk) * (int64_t)4)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5)) * ((int64_t)x_stride_n))))));
    } else {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      *(ulonglong4*)(x_bf16_local + (chunk * 16)) = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
    }
  }
  *(ulonglong4*)(weight_local + 0) = tl::load_global_256(&(*(ulonglong4*)(weight + ((((int)threadIdx.x) & 31) * 16))));
  #pragma unroll
  for (int local_norm_row = 0; local_norm_row < 2; ++local_norm_row) {
    partial = 0x0p+0f/*0.000000e+00*/;
    for (int k = 0; k < 4; ++k) {
      float4 __1;
      uint2 v_ = *(uint2*)(x_bf16_local + ((local_norm_row * 16) + (k * 4)));
      ((float2*)(&__1))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[0]);
      ((float2*)(&__1))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v_))[1]);
      *(float4*)(x_fp32_local + ((local_norm_row * 16) + (k * 4))) = __1;
    }
    #pragma unroll
    for (int k_1 = 0; k_1 < 16; ++k_1) {
      norm_sq_local[k_1] = (x_fp32_local[((local_norm_row * 16) + k_1)] * x_fp32_local[((local_norm_row * 16) + k_1)]);
    }
    float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
    *(float2*)(partial_local + 0) = make_float2(broadcast_var_1, broadcast_var_1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      partial_local[0] = (partial_local[0] + norm_sq_local[(i * 2)]);
      partial_local[1] = (partial_local[1] + norm_sq_local[((i * 2) + 1)]);
    }
    partial = (partial_local[0] + partial_local[1]);
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
      partial = (partial + __shfl_xor_sync((uint)4294967295, partial, (1 << (4 - r)), 32));
    }
    rstd_local[local_norm_row] = partial;
  }
  #pragma unroll
  for (int local_norm_row_1 = 0; local_norm_row_1 < 2; ++local_norm_row_1) {
    rstd_local[local_norm_row_1] = rsqrtf(((rstd_local[local_norm_row_1] / 0x1p+9f/*5.120000e+02*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  }
  #pragma unroll
  for (int local_norm_row_2 = 0; local_norm_row_2 < 2; ++local_norm_row_2) {
    for (int k_2 = 0; k_2 < 4; ++k_2) {
      float4 __2;
        float4 __3;
          float4 v__1 = *(float4*)(x_fp32_local + ((local_norm_row_2 * 16) + (k_2 * 4)));
          float4 v__2 = make_float4(rstd_local[local_norm_row_2], rstd_local[local_norm_row_2], rstd_local[local_norm_row_2], rstd_local[local_norm_row_2]);
          *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__1.x)), *(float2*)(&(v__2.x)));
          *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__1.z)), *(float2*)(&(v__2.z)));
        float4 __4;
        uint2 v__3 = *(uint2*)(weight_local + (k_2 * 4));
        ((float2*)(&__4))[0] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__3))[0]);
        ((float2*)(&__4))[1] = __bfloat1622float2((reinterpret_cast<__nv_bfloat162*>(&v__3))[1]);
        *(float2*)(&(__2.x)) = tl::mul2(*(float2*)(&(__3.x)), *(float2*)(&(__4.x)));
        *(float2*)(&(__2.z)) = tl::mul2(*(float2*)(&(__3.z)), *(float2*)(&(__4.z)));
      *(float4*)(x_fp32_local + ((local_norm_row_2 * 16) + (k_2 * 4))) = __2;
      uint2 __5;
      float4 v__4 = *(float4*)(x_fp32_local + ((local_norm_row_2 * 16) + (k_2 * 4)));
      (reinterpret_cast<__nv_bfloat162*>(&__5))[0] = __float22bfloat162_rn(((float2*)(&v__4))[0]);
      (reinterpret_cast<__nv_bfloat162*>(&__5))[1] = __float22bfloat162_rn(((float2*)(&v__4))[1]);
      *(uint2*)(x_bf16_local + ((local_norm_row_2 * 16) + (k_2 * 4))) = __5;
    }
  }
  if (28 <= (((int)threadIdx.x) & 31)) {
    #pragma unroll
    for (int chunk_1 = 0; chunk_1 < 2; ++chunk_1) {
      #pragma unroll
      for (int shared_pass = 0; shared_pass < 2; ++shared_pass) {
        *(uint4*)(rope_shared + (((((chunk_1 * 256) + ((((int)threadIdx.x) >> 5) * 64)) + ((((int)threadIdx.x) & 31) * 16)) + (shared_pass * 8)) - 448)) = *(uint4*)(x_bf16_local + ((chunk_1 * 16) + (shared_pass * 8)));
      }
    }
  }
  __syncwarp();
  __syncthreads();
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if ((((((int)blockIdx.x) * 8) + (i_1 * 4)) + (((int)threadIdx.x) >> 5)) < n) {
      float x0 = ((float)rope_shared[((i_1 * 256) + (((int)threadIdx.x) * 2))]);
      float x1 = ((float)rope_shared[(((i_1 * 256) + (((int)threadIdx.x) * 2)) + 1)]);
      float cos_val = cos_1[((((int64_t)positions[(((((int64_t)((int)blockIdx.x)) * (int64_t)8) + (((int64_t)i_1) * (int64_t)4)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5))]) * ((int64_t)cos_sin_stride)) + (((int64_t)((int)threadIdx.x)) & (int64_t)31))];
      float sin_val = sin_1[((((int64_t)positions[(((((int64_t)((int)blockIdx.x)) * (int64_t)8) + (((int64_t)i_1) * (int64_t)4)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5))]) * ((int64_t)cos_sin_stride)) + (((int64_t)((int)threadIdx.x)) & (int64_t)31))];
      rope_shared[((i_1 * 256) + (((int)threadIdx.x) * 2))] = ((bfloat16_t)__fmaf_rn(x0, cos_val, ((x1 * sin_val) * -0x1p+0f/*-1.000000e+00*/)));
      rope_shared[(((i_1 * 256) + (((int)threadIdx.x) * 2)) + 1)] = ((bfloat16_t)__fmaf_rn(x0, sin_val, (x1 * cos_val)));
    }
  }
  __syncwarp();
  __syncthreads();
  if (28 <= (((int)threadIdx.x) & 31)) {
    #pragma unroll
    for (int chunk_2 = 0; chunk_2 < 2; ++chunk_2) {
      #pragma unroll
      for (int shared_pass_1 = 0; shared_pass_1 < 2; ++shared_pass_1) {
        *(uint4*)(x_bf16_local + ((chunk_2 * 16) + (shared_pass_1 * 8))) = *(uint4*)(rope_shared + (((((chunk_2 * 256) + ((((int)threadIdx.x) >> 5) * 64)) + ((((int)threadIdx.x) & 31) * 16)) + (shared_pass_1 * 8)) - 448));
      }
    }
  }
  #pragma unroll
  for (int local_group = 0; local_group < 2; ++local_group) {
    partial_float = 0x0p+0f/*0.000000e+00*/;
    bfloat16_t broadcast_var_2 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
    *(uint1*)(pair_max_local + 0) = make_uint1(__pack_nv_bfloat162(broadcast_var_2, broadcast_var_2));
    for (int value_index = 0; value_index < 8; ++value_index) {
      uint1 __6;
        uint1 v__5 = *(uint1*)(pair_max_local + 0);
        uint1 __7;
        uint1 v__6 = *(uint1*)(x_bf16_local + ((local_group * 16) + (value_index * 2)));
        ((nv_bfloat162*)(&(__7.x)))->x = __habs(((nv_bfloat162*)(&(v__6.x)))->x);
        ((nv_bfloat162*)(&(__7.x)))->y = __habs(((nv_bfloat162*)(&(v__6.x)))->y);
        *(uint1*)(&(__6.x)) = tl::to_uint1(tl::max2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__5.x))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(__7.x)))));
      *(uint1*)(pair_max_local + 0) = __6;
    }
    partial_float = ((float)cutlass::bfloat16_t(__hmax((pair_max_local[0]).to_nv_bfloat16(), (pair_max_local[1]).to_nv_bfloat16())));
    partial_float = max(partial_float, __shfl_xor_sync((uint)4294967295, partial_float, 1, 32));
    scale_f32_local[local_group] = partial_float;
  }
  #pragma unroll
  for (int chunk_3 = 0; chunk_3 < 2; ++chunk_3) {
    float amax = max(scale_f32_local[chunk_3], 0x1.a36e2eb1c432dp-14f/*1.000000e-04*/);
    float v__7 = amax * 0x1.24924ap-9f/*2.232143e-03*/;
    uint v__8 = ((((*(uint *)(&(v__7))) - (uint)1) >> (uint)23) + (uint)1) - (uint)127;
    ushort v__9 = (ushort)((127 - (*(int *)(&(v__8)))) << 7);
    scale_bf16_local[chunk_3] = (*(bfloat16_t *)(&(v__9)));
    int v__10 = ((*(int *)(&(v__8))) + 127) << 23;
    sf_f32_local[chunk_3] = (*(float *)(&(v__10)));
    sf_u8_local[chunk_3] = ((uchar)((*(int *)(&(v__8))) + 127));
    for (int offset = 0; offset < 2; ++offset) {
      fp8_e4_8_t __8;
      uint4 __9;
        uint4 v__11 = *(uint4*)(x_bf16_local + ((chunk_3 * 16) + (offset * 8)));
        uint4 v__12 = make_uint4(__pack_nv_bfloat162(scale_bf16_local[chunk_3], scale_bf16_local[chunk_3]), __pack_nv_bfloat162(scale_bf16_local[chunk_3], scale_bf16_local[chunk_3]), __pack_nv_bfloat162(scale_bf16_local[chunk_3], scale_bf16_local[chunk_3]), __pack_nv_bfloat162(scale_bf16_local[chunk_3], scale_bf16_local[chunk_3]));
        *(uint1*)(&(__9.x)) = tl::to_uint1(tl::mul2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__11.x))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__12.x)))));
        *(uint1*)(&(__9.y)) = tl::to_uint1(tl::mul2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__11.y))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__12.y)))));
        *(uint1*)(&(__9.z)) = tl::to_uint1(tl::mul2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__11.z))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__12.z)))));
        *(uint1*)(&(__9.w)) = tl::to_uint1(tl::mul2(tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__11.w))), tl::from_uint1<__nv_bfloat162>(*(uint1*)(&(v__12.w)))));
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__8))[0] = __tl_cvt_bfloat162_to_fp8x2((reinterpret_cast<__nv_bfloat162*>(&__9))[0], __NV_E4M3);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__8))[1] = __tl_cvt_bfloat162_to_fp8x2((reinterpret_cast<__nv_bfloat162*>(&__9))[1], __NV_E4M3);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__8))[2] = __tl_cvt_bfloat162_to_fp8x2((reinterpret_cast<__nv_bfloat162*>(&__9))[2], __NV_E4M3);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__8))[3] = __tl_cvt_bfloat162_to_fp8x2((reinterpret_cast<__nv_bfloat162*>(&__9))[3], __NV_E4M3);
      *(fp8_e4_8_t*)(quant_local + ((chunk_3 * 16) + (offset * 8))) = __8;
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
  #pragma unroll
  for (int local_group_1 = 0; local_group_1 < 2; ++local_group_1) {
    bfloat16_t out_bf16_local_cast[16];
    if ((((((int)blockIdx.x) * 8) + (local_group_1 * 4)) + (((int)threadIdx.x) >> 5)) < n) {
      for (int k_3 = 0; k_3 < 4; ++k_3) {
        uint2 __10;
        float4 __11;
          float4 __12;
          fp8_e4_4_t v__13 = *(fp8_e4_4_t*)(quant_local + ((local_group_1 * 16) + (k_3 * 4)));
          ((float2*)(&__12))[0] = __tl_cvt_fp8x2_to_float2((reinterpret_cast<__nv_fp8x2_storage_t*>(&v__13))[0], __NV_E4M3);
          ((float2*)(&__12))[1] = __tl_cvt_fp8x2_to_float2((reinterpret_cast<__nv_fp8x2_storage_t*>(&v__13))[1], __NV_E4M3);
          float4 v__14 = make_float4(sf_f32_local[local_group_1], sf_f32_local[local_group_1], sf_f32_local[local_group_1], sf_f32_local[local_group_1]);
          *(float2*)(&(__11.x)) = tl::mul2(*(float2*)(&(__12.x)), *(float2*)(&(v__14.x)));
          *(float2*)(&(__11.z)) = tl::mul2(*(float2*)(&(__12.z)), *(float2*)(&(v__14.z)));
        (reinterpret_cast<__nv_bfloat162*>(&__10))[0] = __float22bfloat162_rn(((float2*)(&__11))[0]);
        (reinterpret_cast<__nv_bfloat162*>(&__10))[1] = __float22bfloat162_rn(((float2*)(&__11))[1]);
        *(uint2*)(out_bf16_local_cast + (k_3 * 4)) = __10;
      }
      tl::store_global_256(&(*(ulonglong4*)(out_bf16 + (((((int64_t)((int)blockIdx.x)) * (int64_t)4096) + (((int64_t)local_group_1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)))), *(ulonglong4*)(out_bf16_local_cast + 0));
    }
  }
  #pragma unroll
  for (int local_group_2 = 0; local_group_2 < 2; ++local_group_2) {
    slot = 0;
    if ((((int)threadIdx.x) % 32) == 0) {
      int condval;
      if (((((((int)blockIdx.x) * 8) + (local_group_2 * 4)) + (((int)threadIdx.x) >> 5)) < n)) {
        condval = slot_mapping[(((((int64_t)((int)blockIdx.x)) * (int64_t)8) + (((int64_t)local_group_2) * (int64_t)4)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)5))];
      } else {
        condval = -1;
      }
      slot = condval;
      slot = ((slot < (num_blocks * 64)) ? slot : -1);
    }
    slot = __shfl_sync((uint)4294967295, slot, 0, 32);
    int slot_block = (slot >> 6);
    int slot_offset = (slot & 63);
    if (0 <= slot) {
      *(fp8_e4_16_t*)(cache_quant + ((((((int64_t)((int)threadIdx.x)) & (int64_t)31) * (int64_t)16) + (((int64_t)slot_block) * ((int64_t)stride_cache_sf_block))) + (((int64_t)slot_offset) * ((int64_t)stride_cache_quant)))) = *(fp8_e4_16_t*)(quant_local + (local_group_2 * 16));
      if ((((int)threadIdx.x) % 2) == 0) {
        cache_sf[((((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)1) + (((int64_t)slot_block) * ((int64_t)stride_cache_sf_block))) + (((int64_t)slot_offset) * ((int64_t)stride_cache_sf)))] = sf_u8_local[local_group_2];
      }
    }
  }
}

