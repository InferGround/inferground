#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/atomic.h>
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <math_constants.h>
#include <curand_kernel.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _fused_sample_kernel(const float* logits, float* lse_workspace, const float* temperatures, int logits_stride, int temp_stride, int total_q);
extern "C" __global__ void _fused_sample_kernel_1(int* candidate_token_ids, const float* logits, float* logprobs, const float* lse_workspace, const int* sample_positions, const uint64_t* seq_seeds, const float* temperatures, const int* top_k, const float* top_p, int k_stride, int logits_stride, int logprobs_stride, int p_stride, int seed_offset, int temp_stride, int total_q);
extern "C" __global__ void __launch_bounds__(128, 3) _fused_sample_kernel(const float* logits, float* lse_workspace, const float* temperatures, int logits_stride, int temp_stride, int total_q) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  float inv_temperature = 0x0p+0f/*0.000000e+00*/;
  float max_v = 0x0p+0f/*0.000000e+00*/;
  float sum_v = 0x0p+0f/*0.000000e+00*/;
  float lf0[32];
  float blk_max_seed[1];
  float blk_max[1];
  float blk_max_result[1];
  float new_max = 0x0p+0f/*0.000000e+00*/;
  float blk_sum[1];
  float blk_sum_result[1];
  float lse0 = 0x0p+0f/*0.000000e+00*/;
  float lse1 = 0x0p+0f/*0.000000e+00*/;
  cudaGridDependencySynchronize();
  inv_temperature = (0x1p+0f/*1.000000e+00*/ / temperatures[(((int64_t)((int)blockIdx.x)) * ((int64_t)temp_stride))]);
  max_v = -0x1.93e5939a08ceap+99f/*-1.000000e+30*/;
  sum_v = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    *(ulonglong4*)(lf0 + (i * 8)) = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)logits_stride))))));
  }
  blk_max_seed[0] = max_v;
  blk_max[0] = -CUDART_INF_F;
  #pragma unroll
  for (int i_1 = 0; i_1 < 32; ++i_1) {
    blk_max[0] = max(blk_max[0], lf0[i_1]);
  }
  blk_max[0] = tl::AllReduce<tl::MaxOp, 128, 1, 0, tl::NamedBarrier<128>>::run(blk_max[0], (&(((float*)workspace_1)[0])));
  blk_max[0] = max(blk_max[0], blk_max_seed[0]);
  blk_max_result[0] = blk_max[0];
  new_max = blk_max_result[0];
  blk_sum[0] = 0x0p+0f/*0.000000e+00*/;
  #pragma unroll
  for (int i_2 = 0; i_2 < 32; ++i_2) {
    blk_sum[0] = (blk_sum[0] + expf(((lf0[i_2] - new_max) * inv_temperature)));
  }
  cudaTriggerProgrammaticLaunchCompletion();
  __syncthreads();
  blk_sum[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(blk_sum[0], (&(((float*)workspace)[0])));
  blk_sum_result[0] = blk_sum[0];
  sum_v = ((expf(((max_v - new_max) * inv_temperature)) * sum_v) + blk_sum_result[0]);
  max_v = new_max;
  lse0 = (logf(sum_v) * -0x1p+0f/*-1.000000e+00*/);
  lse1 = (max_v * -0x1p+0f/*-1.000000e+00*/);
  if (((int)threadIdx.x) == 0) {
    device_assert_with_msg((isfinite(sum_v) && (0x0p+0f/*0.000000e+00*/ < sum_v)), "Invalid logits: contains NaN or +inf, or all entries are -inf\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/fused_sample.py:218 in _fused_sample\n");
    lse_workspace[(((int64_t)((int)blockIdx.x)) * (int64_t)2)] = lse0;
    lse_workspace[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + (int64_t)1)] = lse1;
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) _fused_sample_kernel_1(int* candidate_token_ids, const float* logits, float* logprobs, const float* lse_workspace, const int* sample_positions, const uint64_t* seq_seeds, const float* temperatures, const int* top_k, const float* top_p, int k_stride, int logits_stride, int logprobs_stride, int p_stride, int seed_offset, int temp_stride, int total_q) {
  curandStatePhilox4_32_10_t __random_generator_state;
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* ps_s = ((void*)((char*)buf_dyn_shmem + 0));
  void* segments = ((void*)((char*)buf_dyn_shmem + 0));
  void* ks_s = ((void*)((char*)buf_dyn_shmem + 16));
  void* desired_s = ((void*)((char*)buf_dyn_shmem + 32));
  void* mask_s = ((void*)((char*)buf_dyn_shmem + 32));
  void* segments_1 = ((void*)((char*)buf_dyn_shmem + 48));
  void* workspace = ((void*)((char*)buf_dyn_shmem + 1056));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 1568));
  void* group_cdf = ((void*)((char*)buf_dyn_shmem + 2080));
  void* selected_group = ((void*)((char*)buf_dyn_shmem + 2144));
  void* cut_s = ((void*)((char*)buf_dyn_shmem + 2160));
  void* segments_2 = ((void*)((char*)buf_dyn_shmem + 10288));
  void* offset_s = ((void*)((char*)buf_dyn_shmem + 16384));
  void* totals = ((void*)((char*)buf_dyn_shmem + 16384));
  void* rt_s = ((void*)((char*)buf_dyn_shmem + 16400));
  void* r_s = ((void*)((char*)buf_dyn_shmem + 16416));
  void* totals_1 = ((void*)((char*)buf_dyn_shmem + 18480));
  void* totals_2 = ((void*)((char*)buf_dyn_shmem + 18496));
  void* totals_3 = ((void*)((char*)buf_dyn_shmem + 18512));
  void* totals_4 = ((void*)((char*)buf_dyn_shmem + 18528));
  int row = 0;
  uint64_t seed_val = (uint64_t)0;
  int draft_row = 0;
  float inv_temperature = 0x0p+0f/*0.000000e+00*/;
  signed char top_p_active = (signed char)0;
  uint ps = (uint)0;
  signed char top_k_active = (signed char)0;
  uint ks = (uint)0;
  float lse0 = 0x0p+0f/*0.000000e+00*/;
  float lse1 = 0x0p+0f/*0.000000e+00*/;
  float max_v = 0x0p+0f/*0.000000e+00*/;
  float threshold = 0x0p+0f/*0.000000e+00*/;
  int cut = 0;
  uint desired = (uint)0;
  uint ps_cur = (uint)0;
  uint ks_cur = (uint)0;
  uint dm = (uint)0;
  uint desired_1 = (uint)0;
  uint ps_cur_1 = (uint)0;
  uint ks_cur_1 = (uint)0;
  uint dm_1 = (uint)0;
  uint desired_2 = (uint)0;
  uint ps_cur_2 = (uint)0;
  uint ks_cur_2 = (uint)0;
  uint dm_2 = (uint)0;
  float logits_frag[32];
  float logits_frag_1[32];
  float logits_frag_2[32];
  uint encoded = (uint)0;
  float threshold_p = 0x0p+0f/*0.000000e+00*/;
  int sel_f = 0;
  float ps_norm = 0x0p+0f/*0.000000e+00*/;
  int cnt_f[1];
  float blk_mass[1];
  float blk_mass_result[1];
  float mass = 0x0p+0f/*0.000000e+00*/;
  float lf[32];
  int mask_groups[32];
  int old_cnt_f = 0;
  int group_counts[4];
  int cnt_f_clear[1];
  uint sample_acc_frag[32];
  float lf_1[32];
  float pf[32];
  uint total = (uint)0;
  uint limit = (uint)0;
  uint rnd = (uint)0;
  uint r = (uint)0;
  int result = 0;
  int offset = 0;
  int idx = 0;
  int slot = 0;
  row = ((int)blockIdx.x);
  uint64_t condval;
  if (((0 <= row) && (row < total_q))) {
    condval = seq_seeds[row];
  } else {
    condval = (uint64_t)0;
  }
  seed_val = (condval + ((uint64_t)seed_offset));
  draft_row = 0;
  if (row < total_q) {
    float condval_1;
    if ((0 <= row)) {
      condval_1 = temperatures[(((int64_t)row) * ((int64_t)temp_stride))];
    } else {
      condval_1 = 0x0p+0f/*0.000000e+00*/;
    }
    inv_temperature = (0x1p+0f/*1.000000e+00*/ / condval_1);
  }
  if (row < total_q) {
    float condval_2;
    if ((0 <= row)) {
      condval_2 = top_p[(((int64_t)row) * ((int64_t)p_stride))];
    } else {
      condval_2 = 0x0p+0f/*0.000000e+00*/;
    }
    top_p_active = ((signed char)(condval_2 < 0x1p+0f/*1.000000e+00*/));
  }
  if (row < total_q) {
    float condval_3;
    if ((((bool)top_p_active)) && ((0 <= row))) {
      condval_3 = top_p[(((int64_t)row) * ((int64_t)p_stride))];
    } else if (((bool)top_p_active)) {
      condval_3 = 0x0p+0f/*0.000000e+00*/;
    }
    ps = (((bool)top_p_active) ? (((uint)(condval_3 * 0x1p+31f/*2.147484e+09*/)) + (uint)1) : (uint)2147483648);
  }
  if (row < total_q) {
    int condval_4;
    if ((0 <= row)) {
      condval_4 = top_k[(((int64_t)row) * ((int64_t)k_stride))];
    } else {
      condval_4 = 0;
    }
    int condval_5;
    if ((0 <= row)) {
      condval_5 = top_k[(((int64_t)row) * ((int64_t)k_stride))];
    } else {
      condval_5 = 0;
    }
    top_k_active = ((signed char)((0 <= condval_4) && (condval_5 < 4096)));
  }
  if (row < total_q) {
    int condval_6;
    if ((((bool)top_k_active)) && ((0 <= row))) {
      condval_6 = top_k[(((int64_t)row) * ((int64_t)k_stride))];
    } else if (((bool)top_k_active)) {
      condval_6 = 0;
    }
    ks = ((uint)(((bool)top_k_active) ? condval_6 : 4097));
  }
  if (row < total_q) {
    if (((int)threadIdx.x) < 1) {
      ((uint*)ps_s)[0] = ps;
    }
  }
  if (row < total_q) {
    if (((int)threadIdx.x) < 1) {
      ((uint*)ks_s)[0] = ks;
    }
  }
  if (row < total_q) {
    if (((int)threadIdx.x) < 1) {
      ((uint*)desired_s)[0] = (uint)0;
    }
  }
  if (row < total_q) {
    cudaGridDependencySynchronize();
  }
  if (row < total_q) {
    float condval_7;
    if ((0 <= row)) {
      condval_7 = lse_workspace[(((int64_t)row) * (int64_t)2)];
    } else {
      condval_7 = 0x0p+0f/*0.000000e+00*/;
    }
    lse0 = condval_7;
  }
  if (row < total_q) {
    float condval_8;
    if ((0 <= row)) {
      condval_8 = lse_workspace[((((int64_t)row) * (int64_t)2) + (int64_t)1)];
    } else {
      condval_8 = 0x0p+0f/*0.000000e+00*/;
    }
    lse1 = condval_8;
  }
  if (row < total_q) {
    max_v = (lse1 * -0x1p+0f/*-1.000000e+00*/);
  }
  if (row < total_q) {
    threshold = -CUDART_INF_F;
  }
  if (row < total_q) {
    cut = 0;
  }
  if (row < total_q) {
    if (((bool)top_p_active) && ((bool)top_k_active)) {
      int row_1 = row;
      float inv_temperature_1 = inv_temperature;
      float lse0_1 = lse0;
      float lse1_1 = lse1;
      uint ps_1 = ps;
      uint ks_1 = ks;
      desired = (uint)0;
      ps_cur = ps_1;
      ks_cur = ks_1;
      dm = (uint)0;
      #pragma unroll
      for (int pass_i = 0; pass_i < 3; ++pass_i) {
        __syncthreads();
        if (0 < pass_i) {
          desired = ((uint*)desired_s)[0];
          ps_cur = ((uint*)ps_s)[0];
          ks_cur = ((uint*)ks_s)[0];
        }
        __syncthreads();
        if (((int)threadIdx.x) == 0) {
tl::st_bulk_shared<8192, 0>((void*)((&(((uint*)segments_2)[0]))));
tl::st_bulk_shared<10240, 0>((void*)((&(((uint*)segments_1)[0]))));
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          float broadcast_var = 0x0p+0f/*0.000000e+00*/;
          ulonglong4 condval_9;
          if (((row_1 < total_q) && (0 <= row_1))) {
            condval_9 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row_1) * ((int64_t)logits_stride))))));
          } else {
            condval_9 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var));
          }
          *(ulonglong4*)(logits_frag + (i * 8)) = condval_9;
        }
        #pragma unroll
        for (int i_1 = 0; i_1 < 32; ++i_1) {
          float x = logits_frag[i_1];
          float _reinterpret_tmp = x;
          float _reinterpret_tmp_1 = x;
          float _reinterpret_tmp_2 = x;
          bool prefix_match = ((((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp)))) ? (~(*(uint *)(&(_reinterpret_tmp_1)))) : ((*(uint *)(&(_reinterpret_tmp_2))) | (uint)2147483648)) ^ desired) & dm) == (uint)0);
          if (prefix_match) {
            float _reinterpret_tmp_3 = x;
            float _reinterpret_tmp_4 = x;
            float _reinterpret_tmp_5 = x;
            float _reinterpret_tmp_6 = x;
            float _reinterpret_tmp_7 = x;
            float _reinterpret_tmp_8 = x;
            AtomicAdd((&(((uint*)segments_2)[((int)(((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp_6)))) ? (~(*(uint *)(&(_reinterpret_tmp_7)))) : ((*(uint *)(&(_reinterpret_tmp_8))) | (uint)2147483648)) >> ((uint)(22 - (pass_i * 11)))) & (uint)2047))])), ((uint)(expf((((logits_frag[i_1] + lse1_1) * inv_temperature_1) + lse0_1)) * 0x1p+31f/*2.147484e+09*/)));
          }
          float _reinterpret_tmp_9 = x;
          float _reinterpret_tmp_10 = x;
          float _reinterpret_tmp_11 = x;
          float _reinterpret_tmp_12 = x;
          float _reinterpret_tmp_13 = x;
          float _reinterpret_tmp_14 = x;
          AtomicAdd((&(((uint*)segments_1)[(prefix_match ? ((int)(((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp_12)))) ? (~(*(uint *)(&(_reinterpret_tmp_13)))) : ((*(uint *)(&(_reinterpret_tmp_14))) | (uint)2147483648)) >> ((uint)(22 - (pass_i * 11)))) & (uint)2047)) : 2048)])), (uint)1);
        }
        __syncthreads();
        tl::CumSum2D<128, 1, true>::run((&(((uint*)segments_2)[0])), (&(((uint*)segments_2)[0])), 4, 512, 512, 512);
        __syncthreads();
        if (((int)threadIdx.x) < 4) {
          ((uint*)totals_2)[((int)threadIdx.x)] = ((uint*)segments_2)[(((int)threadIdx.x) * 512)];
        }
        __syncthreads();
        tl::CumSum1D<128, true>::run((&(((uint*)totals_2)[0])), (&(((uint*)totals_2)[0])), 4);
        __syncthreads();
        #pragma unroll
        for (int i_2 = 0; i_2 < 4; ++i_2) {
          if (i_2 < 3) {
            uint4 __1;
              uint4 v_ = *(uint4*)(((uint*)segments_2) + ((i_2 * 512) + (((int)threadIdx.x) * 4)));
              uint4 v__1 = make_uint4(((uint*)totals_2)[(i_2 + 1)], ((uint*)totals_2)[(i_2 + 1)], ((uint*)totals_2)[(i_2 + 1)], ((uint*)totals_2)[(i_2 + 1)]);
              __1.x = (v_.x+v__1.x);
              __1.y = (v_.y+v__1.y);
              __1.z = (v_.z+v__1.z);
              __1.w = (v_.w+v__1.w);
            *(uint4*)(((uint*)segments_2) + ((i_2 * 512) + (((int)threadIdx.x) * 4))) = __1;
          }
        }
        __syncthreads();
        tl::CumSum2D<128, 1, true>::run((&(((uint*)segments_1)[0])), (&(((uint*)segments_1)[0])), 4, 512, 512, 512);
        __syncthreads();
        if (((int)threadIdx.x) < 4) {
          ((uint*)totals_1)[((int)threadIdx.x)] = ((uint*)segments_1)[(((int)threadIdx.x) * 512)];
        }
        __syncthreads();
        tl::CumSum1D<128, true>::run((&(((uint*)totals_1)[0])), (&(((uint*)totals_1)[0])), 4);
        __syncthreads();
        #pragma unroll
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          if (i_3 < 3) {
            uint4 __2;
              uint4 v__2 = *(uint4*)(((uint*)segments_1) + ((i_3 * 512) + (((int)threadIdx.x) * 4)));
              uint4 v__3 = make_uint4(((uint*)totals_1)[(i_3 + 1)], ((uint*)totals_1)[(i_3 + 1)], ((uint*)totals_1)[(i_3 + 1)], ((uint*)totals_1)[(i_3 + 1)]);
              __2.x = (v__2.x+v__3.x);
              __2.y = (v__2.y+v__3.y);
              __2.z = (v__2.z+v__3.z);
              __2.w = (v__2.w+v__3.w);
            *(uint4*)(((uint*)segments_1) + ((i_3 * 512) + (((int)threadIdx.x) * 4))) = __2;
          }
        }
        __syncthreads();
        #pragma unroll
        for (int i_4 = 0; i_4 < 16; ++i_4) {
          uint prev = ((((i_4 * 128) + ((int)threadIdx.x)) < 2047) ? ((uint*)segments_2)[(((i_4 * 128) + ((int)threadIdx.x)) + 1)] : (uint)0);
          bool p_hit = (ps_cur <= ((uint*)segments_2)[((i_4 * 128) + ((int)threadIdx.x))]);
          uint topk_prev = ((((i_4 * 128) + ((int)threadIdx.x)) < 2047) ? ((uint*)segments_1)[(((i_4 * 128) + ((int)threadIdx.x)) + 1)] : (uint)0);
          bool k_hit = (ks_cur <= ((uint*)segments_1)[((i_4 * 128) + ((int)threadIdx.x))]);
          if (((p_hit || k_hit) && (prev < ps_cur)) && (topk_prev < ks_cur)) {
            ((uint*)desired_s)[0] = (desired | (((uint)((i_4 * 128) + ((int)threadIdx.x))) << ((uint)(22 - (pass_i * 11)))));
          }
          if (((p_hit || k_hit) && (prev < ps_cur)) && (topk_prev < ks_cur)) {
            ((uint*)ps_s)[0] = (ps_cur - prev);
          }
          if (((p_hit || k_hit) && (prev < ps_cur)) && (topk_prev < ks_cur)) {
            ((uint*)ks_s)[0] = (ks_cur - topk_prev);
          }
        }
        dm = (dm | ((uint)2047 << ((uint)(22 - (pass_i * 11)))));
      }
    } else {
      if ((bool)top_p_active) {
        int row_2 = row;
        float inv_temperature_2 = inv_temperature;
        float lse0_2 = lse0;
        float lse1_2 = lse1;
        uint ps_2 = ps;
        uint ks_2 = ks;
        desired_1 = (uint)0;
        ps_cur_1 = ps_2;
        ks_cur_1 = ks_2;
        dm_1 = (uint)0;
        #pragma unroll
        for (int pass_i_1 = 0; pass_i_1 < 3; ++pass_i_1) {
          __syncthreads();
          if (0 < pass_i_1) {
            desired_1 = ((uint*)desired_s)[0];
            ps_cur_1 = ((uint*)ps_s)[0];
            ks_cur_1 = ((uint*)ks_s)[0];
          }
          __syncthreads();
          if (((int)threadIdx.x) == 0) {
tl::st_bulk_shared<8192, 0>((void*)((&(((uint*)segments_2)[0]))));
          }
          __syncthreads();
          #pragma unroll
          for (int i_5 = 0; i_5 < 4; ++i_5) {
            float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
            ulonglong4 condval_10;
            if (((row_2 < total_q) && (0 <= row_2))) {
              condval_10 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_5) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row_2) * ((int64_t)logits_stride))))));
            } else {
              condval_10 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1), *(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1), *(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1), *(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1));
            }
            *(ulonglong4*)(logits_frag_1 + (i_5 * 8)) = condval_10;
          }
          #pragma unroll
          for (int i_6 = 0; i_6 < 32; ++i_6) {
            float x_1 = logits_frag_1[i_6];
            float _reinterpret_tmp_15 = x_1;
            float _reinterpret_tmp_16 = x_1;
            float _reinterpret_tmp_17 = x_1;
            bool prefix_match_1 = ((((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp_15)))) ? (~(*(uint *)(&(_reinterpret_tmp_16)))) : ((*(uint *)(&(_reinterpret_tmp_17))) | (uint)2147483648)) ^ desired_1) & dm_1) == (uint)0);
            if (prefix_match_1) {
              float _reinterpret_tmp_18 = x_1;
              float _reinterpret_tmp_19 = x_1;
              float _reinterpret_tmp_20 = x_1;
              float _reinterpret_tmp_21 = x_1;
              float _reinterpret_tmp_22 = x_1;
              float _reinterpret_tmp_23 = x_1;
              AtomicAdd((&(((uint*)segments_2)[((int)(((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp_21)))) ? (~(*(uint *)(&(_reinterpret_tmp_22)))) : ((*(uint *)(&(_reinterpret_tmp_23))) | (uint)2147483648)) >> ((uint)(22 - (pass_i_1 * 11)))) & (uint)2047))])), ((uint)(expf((((logits_frag_1[i_6] + lse1_2) * inv_temperature_2) + lse0_2)) * 0x1p+31f/*2.147484e+09*/)));
            }
          }
          __syncthreads();
          tl::CumSum2D<128, 1, true>::run((&(((uint*)segments_2)[0])), (&(((uint*)segments_2)[0])), 4, 512, 512, 512);
          __syncthreads();
          if (((int)threadIdx.x) < 4) {
            ((uint*)totals_3)[((int)threadIdx.x)] = ((uint*)segments_2)[(((int)threadIdx.x) * 512)];
          }
          __syncthreads();
          tl::CumSum1D<128, true>::run((&(((uint*)totals_3)[0])), (&(((uint*)totals_3)[0])), 4);
          __syncthreads();
          #pragma unroll
          for (int i_7 = 0; i_7 < 4; ++i_7) {
            if (i_7 < 3) {
              uint4 __3;
                uint4 v__4 = *(uint4*)(((uint*)segments_2) + ((i_7 * 512) + (((int)threadIdx.x) * 4)));
                uint4 v__5 = make_uint4(((uint*)totals_3)[(i_7 + 1)], ((uint*)totals_3)[(i_7 + 1)], ((uint*)totals_3)[(i_7 + 1)], ((uint*)totals_3)[(i_7 + 1)]);
                __3.x = (v__4.x+v__5.x);
                __3.y = (v__4.y+v__5.y);
                __3.z = (v__4.z+v__5.z);
                __3.w = (v__4.w+v__5.w);
              *(uint4*)(((uint*)segments_2) + ((i_7 * 512) + (((int)threadIdx.x) * 4))) = __3;
            }
          }
          __syncthreads();
          #pragma unroll
          for (int i_8 = 0; i_8 < 16; ++i_8) {
            uint prev_1 = ((((i_8 * 128) + ((int)threadIdx.x)) < 2047) ? ((uint*)segments_2)[(((i_8 * 128) + ((int)threadIdx.x)) + 1)] : (uint)0);
            bool p_hit_1 = (ps_cur_1 <= ((uint*)segments_2)[((i_8 * 128) + ((int)threadIdx.x))]);
            if (p_hit_1 && (prev_1 < ps_cur_1)) {
              ((uint*)desired_s)[0] = (desired_1 | (((uint)((i_8 * 128) + ((int)threadIdx.x))) << ((uint)(22 - (pass_i_1 * 11)))));
            }
            if (p_hit_1 && (prev_1 < ps_cur_1)) {
              ((uint*)ps_s)[0] = (ps_cur_1 - prev_1);
            }
          }
          dm_1 = (dm_1 | ((uint)2047 << ((uint)(22 - (pass_i_1 * 11)))));
        }
      } else {
        if ((bool)top_k_active) {
          desired_2 = (uint)0;
        }
        if ((bool)top_k_active) {
          ps_cur_2 = ps;
        }
        if ((bool)top_k_active) {
          ks_cur_2 = ks;
        }
        if ((bool)top_k_active) {
          dm_2 = (uint)0;
        }
        if ((bool)top_k_active) {
          #pragma unroll
          for (int pass_i_2 = 0; pass_i_2 < 3; ++pass_i_2) {
            __syncthreads();
            if (0 < pass_i_2) {
              desired_2 = ((uint*)desired_s)[0];
              ps_cur_2 = ((uint*)ps_s)[0];
              ks_cur_2 = ((uint*)ks_s)[0];
            }
            __syncthreads();
            if (((int)threadIdx.x) == 0) {
tl::st_bulk_shared<10240, 0>((void*)((&(((uint*)segments_1)[0]))));
            }
            __syncthreads();
            #pragma unroll
            for (int i_9 = 0; i_9 < 4; ++i_9) {
              float broadcast_var_2 = 0x0p+0f/*0.000000e+00*/;
              ulonglong4 condval_11;
              if ((0 <= row)) {
                condval_11 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_9) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
              } else {
                condval_11 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2), *(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2), *(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2), *(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2));
              }
              *(ulonglong4*)(logits_frag_2 + (i_9 * 8)) = condval_11;
            }
            #pragma unroll
            for (int i_10 = 0; i_10 < 32; ++i_10) {
              float x_2 = logits_frag_2[i_10];
              float _reinterpret_tmp_24 = x_2;
              float _reinterpret_tmp_25 = x_2;
              float _reinterpret_tmp_26 = x_2;
              bool prefix_match_2 = ((((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp_24)))) ? (~(*(uint *)(&(_reinterpret_tmp_25)))) : ((*(uint *)(&(_reinterpret_tmp_26))) | (uint)2147483648)) ^ desired_2) & dm_2) == (uint)0);
              float _reinterpret_tmp_27 = x_2;
              float _reinterpret_tmp_28 = x_2;
              float _reinterpret_tmp_29 = x_2;
              float _reinterpret_tmp_30 = x_2;
              float _reinterpret_tmp_31 = x_2;
              float _reinterpret_tmp_32 = x_2;
              AtomicAdd((&(((uint*)segments_1)[(prefix_match_2 ? ((int)(((((uint)2147483648 < (*(uint *)(&(_reinterpret_tmp_30)))) ? (~(*(uint *)(&(_reinterpret_tmp_31)))) : ((*(uint *)(&(_reinterpret_tmp_32))) | (uint)2147483648)) >> ((uint)(22 - (pass_i_2 * 11)))) & (uint)2047)) : 2048)])), (uint)1);
            }
            __syncthreads();
            tl::CumSum2D<128, 1, true>::run((&(((uint*)segments_1)[0])), (&(((uint*)segments_1)[0])), 4, 512, 512, 512);
            __syncthreads();
            if (((int)threadIdx.x) < 4) {
              ((uint*)totals_4)[((int)threadIdx.x)] = ((uint*)segments_1)[(((int)threadIdx.x) * 512)];
            }
            __syncthreads();
            tl::CumSum1D<128, true>::run((&(((uint*)totals_4)[0])), (&(((uint*)totals_4)[0])), 4);
            __syncthreads();
            #pragma unroll
            for (int i_11 = 0; i_11 < 4; ++i_11) {
              if (i_11 < 3) {
                uint4 __4;
                  uint4 v__6 = *(uint4*)(((uint*)segments_1) + ((i_11 * 512) + (((int)threadIdx.x) * 4)));
                  uint4 v__7 = make_uint4(((uint*)totals_4)[(i_11 + 1)], ((uint*)totals_4)[(i_11 + 1)], ((uint*)totals_4)[(i_11 + 1)], ((uint*)totals_4)[(i_11 + 1)]);
                  __4.x = (v__6.x+v__7.x);
                  __4.y = (v__6.y+v__7.y);
                  __4.z = (v__6.z+v__7.z);
                  __4.w = (v__6.w+v__7.w);
                *(uint4*)(((uint*)segments_1) + ((i_11 * 512) + (((int)threadIdx.x) * 4))) = __4;
              }
            }
            __syncthreads();
            #pragma unroll
            for (int i_12 = 0; i_12 < 16; ++i_12) {
              uint topk_prev_1 = ((((i_12 * 128) + ((int)threadIdx.x)) < 2047) ? ((uint*)segments_1)[(((i_12 * 128) + ((int)threadIdx.x)) + 1)] : (uint)0);
              bool k_hit_1 = (ks_cur_2 <= ((uint*)segments_1)[((i_12 * 128) + ((int)threadIdx.x))]);
              if (k_hit_1 && (topk_prev_1 < ks_cur_2)) {
                ((uint*)desired_s)[0] = (desired_2 | (((uint)((i_12 * 128) + ((int)threadIdx.x))) << ((uint)(22 - (pass_i_2 * 11)))));
              }
              if (k_hit_1 && (topk_prev_1 < ks_cur_2)) {
                ((uint*)ks_s)[0] = (ks_cur_2 - topk_prev_1);
              }
            }
            dm_2 = (dm_2 | ((uint)2047 << ((uint)(22 - (pass_i_2 * 11)))));
          }
        }
      }
    }
  }
  __syncthreads();
  if (row < total_q) {
    if (((bool)top_p_active) || ((bool)top_k_active)) {
      encoded = min(max(((uint*)desired_s)[0], (uint)8388607), (uint)4286578688);
    }
  }
  if (row < total_q) {
    if (((bool)top_p_active) || ((bool)top_k_active)) {
      uint e = encoded;
      uint v__8 = e ^ (((uint)(((int)(~e)) >> 31)) | (uint)2147483648);
      threshold = (*(float *)(&(v__8)));
      threshold_p = expf((((threshold + lse1) * inv_temperature) + lse0));
      sel_f = ((int)min(((uint*)ks_s)[0], (uint)4096));
      ps_norm = (((float)((uint*)ps_s)[0]) / 0x1p+31f/*2.147484e+09*/);
      if ((bool)top_p_active) {
        if (0x0p+0f/*0.000000e+00*/ < threshold_p) {
          sel_f = min(sel_f, ((int)ceilf(min((ps_norm / threshold_p), 0x1p+12f/*4.096000e+03*/))));
        }
      }
      if ((bool)top_p_active) {
        if (threshold_p <= 0x0p+0f/*0.000000e+00*/) {
          sel_f = 0;
        }
      }
      if (((int)threadIdx.x) < 1) {
        ((int*)cut_s)[0] = 4096;
      }
      cnt_f[0] = 0;
      blk_mass[0] = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int i_13 = 0; i_13 < 4; ++i_13) {
        float broadcast_var_3 = 0x0p+0f/*0.000000e+00*/;
        ulonglong4 condval_12;
        if ((0 <= row)) {
          condval_12 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_13) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
        } else {
          condval_12 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3), *(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3), *(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3), *(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3));
        }
        *(ulonglong4*)(lf + (i_13 * 8)) = condval_12;
      }
      __syncthreads();
      if (sel_f <= cnt_f[0]) {
        #pragma unroll
        for (int i_14 = 0; i_14 < 32; ++i_14) {
          if (lf[i_14] <= threshold) {
            lf[i_14] = -CUDART_INF_F;
          }
        }
      } else {
        #pragma unroll
        for (int i_15 = 0; i_15 < 8; ++i_15) {
          int4 __5;
          ushort4 __6;
            float4 v__9 = *(float4*)(lf + (i_15 * 4));
            float4 v__10 = make_float4(threshold, threshold, threshold, threshold);
            __6.x = (v__9.x==v__10.x);
            __6.y = (v__9.y==v__10.y);
            __6.z = (v__9.z==v__10.z);
            __6.w = (v__9.w==v__10.w);
          __5.x = (int)(__6.x);
          __5.y = (int)(__6.y);
          __5.z = (int)(__6.z);
          __5.w = (int)(__6.w);
          *(int4*)(mask_groups + (i_15 * 4)) = __5;
        }
        old_cnt_f = cnt_f[0];
        cnt_f_clear[0] = 0;
        #pragma unroll
        for (int rv = 0; rv < 32; ++rv) {
          cnt_f_clear[0] = (cnt_f_clear[0] + mask_groups[(((rv & 3) * 8) + (rv >> 2))]);
        }
        cnt_f_clear[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(cnt_f_clear[0], (&(((int*)workspace_1)[0])));
        cnt_f[0] = (cnt_f[0] + cnt_f_clear[0]);
        __syncthreads();
        if (cnt_f[0] <= sel_f) {
          #pragma unroll
          for (int i_16 = 0; i_16 < 32; ++i_16) {
            if (lf[i_16] < threshold) {
              lf[i_16] = -CUDART_INF_F;
            }
          }
          if (((old_cnt_f < cnt_f[0]) && (cnt_f[0] == sel_f)) && (((int)threadIdx.x) == 0)) {
            ((int*)cut_s)[0] = 4095;
          }
        } else {
          #pragma unroll
          for (int i_17 = 0; i_17 < 4; ++i_17) {
            group_counts[i_17] = 0;
            #pragma unroll
            for (int rv_1 = 0; rv_1 < 8; ++rv_1) {
              group_counts[i_17] = (group_counts[i_17] + mask_groups[((i_17 * 8) + rv_1)]);
            }
            group_counts[i_17] = tl::AllReduce<tl::SumOp, 32, 1, 0, tl::NamedBarrier<128>>::run(group_counts[i_17]);
          }
          if ((((int)threadIdx.x) % 32) == 0) {
            #pragma unroll
            for (int i_18 = 0; i_18 < 4; ++i_18) {
              ((int*)group_cdf)[((i_18 * 4) + (((int)threadIdx.x) >> 5))] = group_counts[i_18];
            }
          }
          __syncthreads();
          tl::CumSum1D<128, false>::run((&(((int*)group_cdf)[0])), (&(((int*)group_cdf)[0])), 16);
          int needed = (sel_f - old_cnt_f);
          __syncthreads();
          if (((int)threadIdx.x) < 16) {
            int condval_13;
            if ((0 < ((int)threadIdx.x))) {
              condval_13 = ((int*)group_cdf)[(((int)threadIdx.x) - 1)];
            } else {
              condval_13 = 0;
            }
            int prev_2 = condval_13;
            if ((prev_2 < needed) && (needed <= ((int*)group_cdf)[((int)threadIdx.x)])) {
              ((int*)selected_group)[0] = ((int)threadIdx.x);
            }
            if ((prev_2 < needed) && (needed <= ((int*)group_cdf)[((int)threadIdx.x)])) {
              ((int*)selected_group)[1] = (needed - prev_2);
            }
          }
          __syncthreads();
          #pragma unroll
          for (int i_19 = 0; i_19 < 8; ++i_19) {
            if ((((i_19 >> 1) * 4) + (((int)threadIdx.x) >> 5)) == ((int*)selected_group)[0]) {
              *(int4*)(((int*)mask_s) + (((((int)threadIdx.x) & 31) * 8) + ((i_19 & 1) * 4))) = *(int4*)(mask_groups + (i_19 * 4));
            }
          }
          __syncthreads();
          tl::CumSum1D<128, false>::run((&(((int*)mask_s)[0])), (&(((int*)mask_s)[0])), 256);
          __syncthreads();
          #pragma unroll
          for (int i_20 = 0; i_20 < 2; ++i_20) {
            int condval_14;
            if ((0 < ((i_20 * 128) + ((int)threadIdx.x)))) {
              condval_14 = ((int*)mask_s)[(((i_20 * 128) + ((int)threadIdx.x)) - 1)];
            } else {
              condval_14 = 0;
            }
            int prev_3 = condval_14;
            if ((prev_3 < ((int*)selected_group)[1]) && (((int*)selected_group)[1] <= ((int*)mask_s)[((i_20 * 128) + ((int)threadIdx.x))])) {
              ((int*)cut_s)[0] = (((((int*)selected_group)[0] * 256) + (i_20 * 128)) + ((int)threadIdx.x));
            }
          }
          __syncthreads();
          #pragma unroll
          for (int i_21 = 0; i_21 < 32; ++i_21) {
            if ((lf[i_21] < threshold) || ((lf[i_21] == threshold) && (((int*)cut_s)[0] < ((((i_21 >> 3) * 1024) + (((int)threadIdx.x) * 8)) + (i_21 & 7))))) {
              lf[i_21] = -CUDART_INF_F;
            }
          }
        }
      }
      #pragma unroll
      for (int i_22 = 0; i_22 < 32; ++i_22) {
        if (-CUDART_INF_F < lf[i_22]) {
          blk_mass[0] = (blk_mass[0] + expf((((lf[i_22] + lse1) * inv_temperature) + lse0)));
        }
      }
      __syncthreads();
      blk_mass[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(blk_mass[0], (&(((float*)workspace)[0])));
      blk_mass_result[0] = blk_mass[0];
      __syncthreads();
      mass = blk_mass_result[0];
      cut = ((int*)cut_s)[0];
      lse0 = (lse0 - logf(mass));
    }
  }
  if (row < total_q) {
    #pragma unroll
    for (int i_23 = 0; i_23 < 8; ++i_23) {
      uint broadcast_var_4 = (uint)0;
      *(uint4*)(sample_acc_frag + (i_23 * 4)) = make_uint4(broadcast_var_4, broadcast_var_4, broadcast_var_4, broadcast_var_4);
    }
  }
  if (row < total_q) {
    #pragma unroll
    for (int i_24 = 0; i_24 < 4; ++i_24) {
      float broadcast_var_5 = 0x0p+0f/*0.000000e+00*/;
      ulonglong4 condval_15;
      if ((0 <= row)) {
        condval_15 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_24) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
      } else {
        condval_15 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5), *(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5), *(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5), *(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5));
      }
      *(ulonglong4*)(lf_1 + (i_24 * 8)) = condval_15;
    }
    if (((bool)top_p_active) || ((bool)top_k_active)) {
      #pragma unroll
      for (int i_25 = 0; i_25 < 32; ++i_25) {
        if ((lf_1[i_25] < threshold) || ((lf_1[i_25] == threshold) && (cut < ((((i_25 >> 3) * 1024) + (((int)threadIdx.x) * 8)) + (i_25 & 7))))) {
          lf_1[i_25] = -CUDART_INF_F;
        } else {
          lf_1[i_25] = (((lf_1[i_25] + lse1) * inv_temperature) + lse0);
        }
      }
    } else {
      #pragma unroll
      for (int i_26 = 0; i_26 < 8; ++i_26) {
        float4 __7;
          float4 __8;
            float4 v__11 = *(float4*)(lf_1 + (i_26 * 4));
            float4 v__12 = make_float4(lse1, lse1, lse1, lse1);
            *(float2*)(&(__8.x)) = tl::add2(*(float2*)(&(v__11.x)), *(float2*)(&(v__12.x)));
            *(float2*)(&(__8.z)) = tl::add2(*(float2*)(&(v__11.z)), *(float2*)(&(v__12.z)));
          float4 v__13 = make_float4(inv_temperature, inv_temperature, inv_temperature, inv_temperature);
          float4 v__14 = make_float4(lse0, lse0, lse0, lse0);
          *(float2*)(&(__7.x)) = tl::fma2(*(float2*)(&(__8.x)), *(float2*)(&(v__13.x)), *(float2*)(&(v__14.x)));
          *(float2*)(&(__7.z)) = tl::fma2(*(float2*)(&(__8.z)), *(float2*)(&(v__13.z)), *(float2*)(&(v__14.z)));
        *(float4*)(lf_1 + (i_26 * 4)) = __7;
      }
    }
    #pragma unroll
    for (int i_27 = 0; i_27 < 8; ++i_27) {
      float4 __9;
      float4 v__15 = *(float4*)(lf_1 + (i_27 * 4));
      __9.x = expf(v__15.x);
      __9.y = expf(v__15.y);
      __9.z = expf(v__15.z);
      __9.w = expf(v__15.w);
      *(float4*)(pf + (i_27 * 4)) = __9;
    }
    if (0 <= row) {
      #pragma unroll
      for (int i_28 = 0; i_28 < 4; ++i_28) {
        tl::store_global_256(&(*(ulonglong4*)(logprobs + (((((int64_t)i_28) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logprobs_stride))))), *(ulonglong4*)(lf_1 + (i_28 * 8)));
      }
    }
    #pragma unroll
    for (int i_29 = 0; i_29 < 8; ++i_29) {
      float broadcast_var_6 = 0x1p+31f/*2.147484e+09*/;
      uint4 __10;
        uint4 v__16 = *(uint4*)(sample_acc_frag + (i_29 * 4));
        uint4 __11;
        float4 __12;
          float4 v__17 = *(float4*)(pf + (i_29 * 4));
          float4 v__18 = make_float4(broadcast_var_6, broadcast_var_6, broadcast_var_6, broadcast_var_6);
          *(float2*)(&(__12.x)) = tl::mul2(*(float2*)(&(v__17.x)), *(float2*)(&(v__18.x)));
          *(float2*)(&(__12.z)) = tl::mul2(*(float2*)(&(v__17.z)), *(float2*)(&(v__18.z)));
        __11.x = (uint)(__12.x);
        __11.y = (uint)(__12.y);
        __11.z = (uint)(__12.z);
        __11.w = (uint)(__12.w);
        __10.x = (v__16.x+__11.x);
        __10.y = (v__16.y+__11.y);
        __10.z = (v__16.z+__11.z);
        __10.w = (v__16.w+__11.w);
      *(uint4*)(sample_acc_frag + (i_29 * 4)) = __10;
    }
  }
  if (row < total_q) {
    curand_init(seed_val, (sample_positions[row] * 3), 0, &__random_generator_state);
  }
  __syncthreads();
  if (row < total_q) {
    #pragma unroll
    for (int i_30 = 0; i_30 < 8; ++i_30) {
      *(uint4*)(((uint*)segments) + ((((i_30 >> 1) * 1024) + (((int)threadIdx.x) * 8)) + ((i_30 & 1) * 4))) = *(uint4*)(sample_acc_frag + (i_30 * 4));
    }
  }
  __syncthreads();
  if (row < total_q) {
    tl::CumSum2D<128, 1, false>::run((&(((uint*)segments)[0])), (&(((uint*)segments)[0])), 4, 1024, 1024, 1024);
  }
  if (row < total_q) {
    __syncthreads();
  }
  if (row < total_q) {
    if (((int)threadIdx.x) < 4) {
      ((uint*)totals)[((int)threadIdx.x)] = ((uint*)segments)[((((int)threadIdx.x) * 1024) + 1023)];
    }
  }
  __syncthreads();
  if (row < total_q) {
    tl::CumSum1D<128, false>::run((&(((uint*)totals)[0])), (&(((uint*)totals)[0])), 4);
  }
  __syncthreads();
  if (row < total_q) {
    #pragma unroll
    for (int i_31 = 0; i_31 < 8; ++i_31) {
      for (int vec_s = 0; vec_s < 4; ++vec_s) {
        if (1023 < (((i_31 * 512) + (((int)threadIdx.x) * 4)) + vec_s)) {
          ((uint*)segments)[(((i_31 * 512) + (((int)threadIdx.x) * 4)) + vec_s)] = (((uint*)segments)[(((i_31 * 512) + (((int)threadIdx.x) * 4)) + vec_s)] + ((uint*)totals)[((i_31 >> 1) - 1)]);
        }
      }
    }
  }
  if (row < total_q) {
    __syncthreads();
  }
  if (row < total_q) {
    if (((int)threadIdx.x) < 1) {
      ((int*)offset_s)[0] = 0;
    }
  }
  if (row < total_q) {
    ((uint*)rt_s)[0] = (uint)0;
  }
  if (row < total_q) {
    ((uint*)rt_s)[1] = ((uint*)segments)[4095];
  }
  __syncthreads();
  if (row < total_q) {
    bool condition = ((uint)0 < ((uint*)rt_s)[1]);
    device_assert_with_msg(condition, "Cannot sample from an all-zero tensor.\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/fused_sample.py:451 in _fused_sample\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/random_sampling.py:125 in sample_offset\n");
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
    uint condval_16;
    if ((0 < k)) {
      condval_16 = ((uint*)segments)[(((int64_t)k) - (int64_t)1)];
    } else {
      condval_16 = (uint)0;
    }
    uint prev_4 = condval_16;
    __syncthreads();
    if ((prev_4 <= r) && (r < ((uint*)segments)[((int64_t)k)])) {
      ((int*)offset_s)[0] = k;
    }
    __syncthreads();
    if ((prev_4 <= r) && (r < ((uint*)segments)[((int64_t)k)])) {
      ((uint*)rt_s)[0] = (r - prev_4);
    }
    result = ((int*)offset_s)[0];
    offset = result;
    idx = offset;
    if (((int)threadIdx.x) == 0) {
      if (0 <= row) {
        candidate_token_ids[row] = idx;
      }
    }
  }
}

