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
extern "C" __global__ void _fused_sample_kernel_1(float* accept_probs, signed char* accept_result_verify, int* candidate_token_ids, float* draft_selected_logprobs, const signed char* is_verify, const int* last_next_n_token_ids, const float* last_nextn_token_logprobs, const float* logits, float* logprobs, const float* lse_workspace, const int* mtp_info_read_rows, const int* sample_positions, const uint64_t* seq_seeds, const float* temperatures, const int* top_k, const float* top_p, int k_stride, int last_nextn_llp_stride0, int logits_stride, int logprobs_stride, int p_stride, int pool_rows, int seed_offset, int temp_stride, int total_q);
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

extern "C" __global__ void __launch_bounds__(128, 4) _fused_sample_kernel_1(float* accept_probs, signed char* accept_result_verify, int* candidate_token_ids, float* draft_selected_logprobs, const signed char* is_verify, const int* last_next_n_token_ids, const float* last_nextn_token_logprobs, const float* logits, float* logprobs, const float* lse_workspace, const int* mtp_info_read_rows, const int* sample_positions, const uint64_t* seq_seeds, const float* temperatures, const int* top_k, const float* top_p, int k_stride, int last_nextn_llp_stride0, int logits_stride, int logprobs_stride, int p_stride, int pool_rows, int seed_offset, int temp_stride, int total_q) {
  curandStatePhilox4_32_10_t __random_generator_state;
  curandStatePhilox4_32_10_t __random_generator_state_1;
  curandStatePhilox4_32_10_t __random_generator_state_2;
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
  void* segments_3 = ((void*)((char*)buf_dyn_shmem + 16384));
  void* totals = ((void*)((char*)buf_dyn_shmem + 18480));
  void* totals_1 = ((void*)((char*)buf_dyn_shmem + 18496));
  void* totals_2 = ((void*)((char*)buf_dyn_shmem + 18512));
  void* totals_3 = ((void*)((char*)buf_dyn_shmem + 18528));
  void* workspace_2 = ((void*)((char*)buf_dyn_shmem + 32768));
  void* workspace_3 = ((void*)((char*)buf_dyn_shmem + 33280));
  void* totals_4 = ((void*)((char*)buf_dyn_shmem + 33792));
  void* totals_5 = ((void*)((char*)buf_dyn_shmem + 33808));
  void* rt_s = ((void*)((char*)buf_dyn_shmem + 33824));
  void* rt_s_rej = ((void*)((char*)buf_dyn_shmem + 33840));
  void* offset_s = ((void*)((char*)buf_dyn_shmem + 33856));
  void* offset_s_1 = ((void*)((char*)buf_dyn_shmem + 33872));
  void* r_s = ((void*)((char*)buf_dyn_shmem + 33888));
  void* r_s_1 = ((void*)((char*)buf_dyn_shmem + 33904));
  int row = 0;
  signed char is_reject_sampling = (signed char)0;
  uint64_t seed_val = (uint64_t)0;
  int draft_row = 0;
  int draft_tid = 0;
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
  int draft_tid_1 = 0;
  __shared__ __align__(16) signed char accepted_s[1];
  float target_lp = 0x0p+0f/*0.000000e+00*/;
  float lf_1[32];
  float pf[32];
  float draft_lf[32];
  uint total = (uint)0;
  uint limit = (uint)0;
  uint rnd = (uint)0;
  uint r = (uint)0;
  int result = 0;
  int offset = 0;
  int idx = 0;
  uint residual_mass[1];
  uint residual_mass_result[1];
  uint total_1 = (uint)0;
  uint limit_1 = (uint)0;
  uint rnd_1 = (uint)0;
  uint r_1 = (uint)0;
  int result_1 = 0;
  int offset_rej = 0;
  int idx_rej = 0;
  int max_prob_tid_seed[1];
  int max_prob_tid[1];
  int max_prob_tid_result[1];
  int slot = 0;
  int slot_1 = 0;
  float fallback_logits[32];
  row = ((int)blockIdx.x);
  bool condval;
  if (((0 <= row) && (row < total_q))) {
    condval = ((bool)is_verify[row]);
  } else {
    condval = (bool)0;
  }
  is_reject_sampling = ((signed char)condval);
  uint64_t condval_1;
  if (((0 <= row) && (row < total_q))) {
    condval_1 = seq_seeds[row];
  } else {
    condval_1 = (uint64_t)0;
  }
  seed_val = (condval_1 + ((uint64_t)seed_offset));
  draft_row = 0;
  if (row < total_q) {
    int condval_2;
    if ((0 <= row)) {
      condval_2 = mtp_info_read_rows[row];
    } else {
      condval_2 = 0;
    }
    draft_row = condval_2;
  }
  if (row < total_q) {
    if (((int)threadIdx.x) == 0) {
      int condval_3;
      if (((0 <= draft_row) && (draft_row < pool_rows))) {
        condval_3 = last_next_n_token_ids[draft_row];
      } else {
        condval_3 = 0;
      }
      draft_tid = condval_3;
    }
  }
  if (row < total_q) {
    if (((int)threadIdx.x) == 0) {
      if (0 <= draft_tid) {
        if (0 <= row) {
          float condval_4;
          if (((((0 <= draft_tid) && (draft_tid < 4096)) && (0 <= draft_row)) && (draft_row < pool_rows))) {
            condval_4 = last_nextn_token_logprobs[((((int64_t)draft_row) * ((int64_t)last_nextn_llp_stride0)) + ((int64_t)draft_tid))];
          } else {
            condval_4 = 0x0p+0f/*0.000000e+00*/;
          }
          draft_selected_logprobs[row] = condval_4;
        }
      } else {
        if (0 <= row) {
          draft_selected_logprobs[row] = -CUDART_INF_F;
        }
      }
    }
  }
  if (row < total_q) {
    float condval_5;
    if ((0 <= row)) {
      condval_5 = temperatures[(((int64_t)row) * ((int64_t)temp_stride))];
    } else {
      condval_5 = 0x0p+0f/*0.000000e+00*/;
    }
    inv_temperature = (0x1p+0f/*1.000000e+00*/ / condval_5);
  }
  if (row < total_q) {
    float condval_6;
    if ((0 <= row)) {
      condval_6 = top_p[(((int64_t)row) * ((int64_t)p_stride))];
    } else {
      condval_6 = 0x0p+0f/*0.000000e+00*/;
    }
    top_p_active = ((signed char)(condval_6 < 0x1p+0f/*1.000000e+00*/));
  }
  if (row < total_q) {
    float condval_7;
    if ((((bool)top_p_active)) && ((0 <= row))) {
      condval_7 = top_p[(((int64_t)row) * ((int64_t)p_stride))];
    } else if (((bool)top_p_active)) {
      condval_7 = 0x0p+0f/*0.000000e+00*/;
    }
    ps = (((bool)top_p_active) ? (((uint)(condval_7 * 0x1p+31f/*2.147484e+09*/)) + (uint)1) : (uint)2147483648);
  }
  if (row < total_q) {
    int condval_8;
    if ((0 <= row)) {
      condval_8 = top_k[(((int64_t)row) * ((int64_t)k_stride))];
    } else {
      condval_8 = 0;
    }
    int condval_9;
    if ((0 <= row)) {
      condval_9 = top_k[(((int64_t)row) * ((int64_t)k_stride))];
    } else {
      condval_9 = 0;
    }
    top_k_active = ((signed char)((0 <= condval_8) && (condval_9 < 4096)));
  }
  if (row < total_q) {
    int condval_10;
    if ((((bool)top_k_active)) && ((0 <= row))) {
      condval_10 = top_k[(((int64_t)row) * ((int64_t)k_stride))];
    } else if (((bool)top_k_active)) {
      condval_10 = 0;
    }
    ks = ((uint)(((bool)top_k_active) ? condval_10 : 4097));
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
    float condval_11;
    if ((0 <= row)) {
      condval_11 = lse_workspace[(((int64_t)row) * (int64_t)2)];
    } else {
      condval_11 = 0x0p+0f/*0.000000e+00*/;
    }
    lse0 = condval_11;
  }
  if (row < total_q) {
    float condval_12;
    if ((0 <= row)) {
      condval_12 = lse_workspace[((((int64_t)row) * (int64_t)2) + (int64_t)1)];
    } else {
      condval_12 = 0x0p+0f/*0.000000e+00*/;
    }
    lse1 = condval_12;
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
          ulonglong4 condval_13;
          if (((row_1 < total_q) && (0 <= row_1))) {
            condval_13 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row_1) * ((int64_t)logits_stride))))));
          } else {
            condval_13 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var));
          }
          *(ulonglong4*)(logits_frag + (i * 8)) = condval_13;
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
          ((uint*)totals_3)[((int)threadIdx.x)] = ((uint*)segments_2)[(((int)threadIdx.x) * 512)];
        }
        __syncthreads();
        tl::CumSum1D<128, true>::run((&(((uint*)totals_3)[0])), (&(((uint*)totals_3)[0])), 4);
        __syncthreads();
        #pragma unroll
        for (int i_2 = 0; i_2 < 4; ++i_2) {
          if (i_2 < 3) {
            uint4 __1;
              uint4 v_ = *(uint4*)(((uint*)segments_2) + ((i_2 * 512) + (((int)threadIdx.x) * 4)));
              uint4 v__1 = make_uint4(((uint*)totals_3)[(i_2 + 1)], ((uint*)totals_3)[(i_2 + 1)], ((uint*)totals_3)[(i_2 + 1)], ((uint*)totals_3)[(i_2 + 1)]);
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
          ((uint*)totals)[((int)threadIdx.x)] = ((uint*)segments_1)[(((int)threadIdx.x) * 512)];
        }
        __syncthreads();
        tl::CumSum1D<128, true>::run((&(((uint*)totals)[0])), (&(((uint*)totals)[0])), 4);
        __syncthreads();
        #pragma unroll
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          if (i_3 < 3) {
            uint4 __2;
              uint4 v__2 = *(uint4*)(((uint*)segments_1) + ((i_3 * 512) + (((int)threadIdx.x) * 4)));
              uint4 v__3 = make_uint4(((uint*)totals)[(i_3 + 1)], ((uint*)totals)[(i_3 + 1)], ((uint*)totals)[(i_3 + 1)], ((uint*)totals)[(i_3 + 1)]);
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
            ulonglong4 condval_14;
            if (((row_2 < total_q) && (0 <= row_2))) {
              condval_14 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_5) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row_2) * ((int64_t)logits_stride))))));
            } else {
              condval_14 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1), *(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1), *(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1), *(unsigned long long*)&make_float2(broadcast_var_1, broadcast_var_1));
            }
            *(ulonglong4*)(logits_frag_1 + (i_5 * 8)) = condval_14;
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
            ((uint*)totals_1)[((int)threadIdx.x)] = ((uint*)segments_2)[(((int)threadIdx.x) * 512)];
          }
          __syncthreads();
          tl::CumSum1D<128, true>::run((&(((uint*)totals_1)[0])), (&(((uint*)totals_1)[0])), 4);
          __syncthreads();
          #pragma unroll
          for (int i_7 = 0; i_7 < 4; ++i_7) {
            if (i_7 < 3) {
              uint4 __3;
                uint4 v__4 = *(uint4*)(((uint*)segments_2) + ((i_7 * 512) + (((int)threadIdx.x) * 4)));
                uint4 v__5 = make_uint4(((uint*)totals_1)[(i_7 + 1)], ((uint*)totals_1)[(i_7 + 1)], ((uint*)totals_1)[(i_7 + 1)], ((uint*)totals_1)[(i_7 + 1)]);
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
              ulonglong4 condval_15;
              if ((0 <= row)) {
                condval_15 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_9) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
              } else {
                condval_15 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2), *(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2), *(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2), *(unsigned long long*)&make_float2(broadcast_var_2, broadcast_var_2));
              }
              *(ulonglong4*)(logits_frag_2 + (i_9 * 8)) = condval_15;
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
              ((uint*)totals_2)[((int)threadIdx.x)] = ((uint*)segments_1)[(((int)threadIdx.x) * 512)];
            }
            __syncthreads();
            tl::CumSum1D<128, true>::run((&(((uint*)totals_2)[0])), (&(((uint*)totals_2)[0])), 4);
            __syncthreads();
            #pragma unroll
            for (int i_11 = 0; i_11 < 4; ++i_11) {
              if (i_11 < 3) {
                uint4 __4;
                  uint4 v__6 = *(uint4*)(((uint*)segments_1) + ((i_11 * 512) + (((int)threadIdx.x) * 4)));
                  uint4 v__7 = make_uint4(((uint*)totals_2)[(i_11 + 1)], ((uint*)totals_2)[(i_11 + 1)], ((uint*)totals_2)[(i_11 + 1)], ((uint*)totals_2)[(i_11 + 1)]);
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
        ulonglong4 condval_16;
        if ((0 <= row)) {
          condval_16 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_13) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
        } else {
          condval_16 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3), *(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3), *(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3), *(unsigned long long*)&make_float2(broadcast_var_3, broadcast_var_3));
        }
        *(ulonglong4*)(lf + (i_13 * 8)) = condval_16;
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
            int condval_17;
            if ((0 < ((int)threadIdx.x))) {
              condval_17 = ((int*)group_cdf)[(((int)threadIdx.x) - 1)];
            } else {
              condval_17 = 0;
            }
            int prev_2 = condval_17;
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
            int condval_18;
            if ((0 < ((i_20 * 128) + ((int)threadIdx.x)))) {
              condval_18 = ((int*)mask_s)[(((i_20 * 128) + ((int)threadIdx.x)) - 1)];
            } else {
              condval_18 = 0;
            }
            int prev_3 = condval_18;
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
    draft_tid_1 = -1;
  }
  if (row < total_q) {
    if (((int)threadIdx.x) == 0) {
      accepted_s[0] = (signed char)1;
    }
  }
  if (row < total_q) {
    __syncthreads();
    if (((int)threadIdx.x) == 0) {
      if ((bool)is_reject_sampling) {
        int condval_19;
        if (((0 <= draft_row) && (draft_row < pool_rows))) {
          condval_19 = last_next_n_token_ids[draft_row];
        } else {
          condval_19 = 0;
        }
        draft_tid_1 = condval_19;
        accepted_s[0] = (signed char)0;
        if (0 <= draft_tid_1) {
          float condval_20;
          if ((((0 <= draft_tid_1) && (draft_tid_1 < 4096)) && (0 <= row))) {
            condval_20 = logits[((((int64_t)row) * ((int64_t)logits_stride)) + ((int64_t)draft_tid_1))];
          } else {
            condval_20 = 0x0p+0f/*0.000000e+00*/;
          }
          target_lp = (((condval_20 + lse1) * inv_temperature) + lse0);
        }
        if (0 <= draft_tid_1) {
          float condval_21;
          if ((((0 <= draft_tid_1) && (draft_tid_1 < 4096)) && (0 <= row))) {
            condval_21 = logits[((((int64_t)row) * ((int64_t)logits_stride)) + ((int64_t)draft_tid_1))];
          } else {
            condval_21 = 0x0p+0f/*0.000000e+00*/;
          }
          float condval_22;
          if ((((0 <= draft_tid_1) && (draft_tid_1 < 4096)) && (0 <= row))) {
            condval_22 = logits[((((int64_t)row) * ((int64_t)logits_stride)) + ((int64_t)draft_tid_1))];
          } else {
            condval_22 = 0x0p+0f/*0.000000e+00*/;
          }
          if ((((bool)top_p_active) || ((bool)top_k_active)) && ((condval_21 < threshold) || ((condval_22 == threshold) && (cut < draft_tid_1)))) {
            target_lp = -CUDART_INF_F;
          }
        }
        if (0 <= draft_tid_1) {
          float condval_23;
          if (((((0 <= draft_tid_1) && (draft_tid_1 < 4096)) && (0 <= draft_row)) && (draft_row < pool_rows))) {
            condval_23 = last_nextn_token_logprobs[((((int64_t)draft_row) * ((int64_t)last_nextn_llp_stride0)) + ((int64_t)draft_tid_1))];
          } else {
            condval_23 = 0x0p+0f/*0.000000e+00*/;
          }
          float accept_lp = min((target_lp - condval_23), 0x0p+0f/*0.000000e+00*/);
          int condval_24;
          if ((0 <= row)) {
            condval_24 = sample_positions[row];
          } else {
            condval_24 = 0;
          }
          int verify_seq = ((condval_24 * 3) + 2);
          curand_init(seed_val, verify_seq, 0, &__random_generator_state);
          accepted_s[0] = ((signed char)(curand_uniform(&__random_generator_state) < expf(accept_lp)));
        }
        if (0 <= row) {
          accept_result_verify[row] = ((signed char)((bool)accepted_s[0]));
        }
        if ((bool)accepted_s[0]) {
          if (0 <= row) {
            candidate_token_ids[row] = draft_tid_1;
          }
        }
      } else {
        if (0 <= row) {
          accept_result_verify[row] = (signed char)1;
        }
      }
    }
  }
  if (row < total_q) {
    __syncthreads();
  }
  if (row < total_q) {
    if (((bool)is_reject_sampling) == (bool)0) {
      #pragma unroll
      for (int i_24 = 0; i_24 < 4; ++i_24) {
        float broadcast_var_5 = 0x0p+0f/*0.000000e+00*/;
        ulonglong4 condval_25;
        if ((0 <= row)) {
          condval_25 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_24) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
        } else {
          condval_25 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5), *(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5), *(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5), *(unsigned long long*)&make_float2(broadcast_var_5, broadcast_var_5));
        }
        *(ulonglong4*)(lf_1 + (i_24 * 8)) = condval_25;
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
    if (((bool)is_reject_sampling) == (bool)1) {
      #pragma unroll
      for (int i_30 = 0; i_30 < 4; ++i_30) {
        float broadcast_var_7 = 0x0p+0f/*0.000000e+00*/;
        ulonglong4 condval_26;
        if ((0 <= row)) {
          condval_26 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_30) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
        } else {
          condval_26 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_7, broadcast_var_7), *(unsigned long long*)&make_float2(broadcast_var_7, broadcast_var_7), *(unsigned long long*)&make_float2(broadcast_var_7, broadcast_var_7), *(unsigned long long*)&make_float2(broadcast_var_7, broadcast_var_7));
        }
        *(ulonglong4*)(lf_1 + (i_30 * 8)) = condval_26;
      }
      if (((bool)top_p_active) || ((bool)top_k_active)) {
        #pragma unroll
        for (int i_31 = 0; i_31 < 32; ++i_31) {
          if ((lf_1[i_31] < threshold) || ((lf_1[i_31] == threshold) && (cut < ((((i_31 >> 3) * 1024) + (((int)threadIdx.x) * 8)) + (i_31 & 7))))) {
            lf_1[i_31] = -CUDART_INF_F;
          } else {
            lf_1[i_31] = (((lf_1[i_31] + lse1) * inv_temperature) + lse0);
          }
        }
      } else {
        #pragma unroll
        for (int i_32 = 0; i_32 < 8; ++i_32) {
          float4 __13;
            float4 __14;
              float4 v__19 = *(float4*)(lf_1 + (i_32 * 4));
              float4 v__20 = make_float4(lse1, lse1, lse1, lse1);
              *(float2*)(&(__14.x)) = tl::add2(*(float2*)(&(v__19.x)), *(float2*)(&(v__20.x)));
              *(float2*)(&(__14.z)) = tl::add2(*(float2*)(&(v__19.z)), *(float2*)(&(v__20.z)));
            float4 v__21 = make_float4(inv_temperature, inv_temperature, inv_temperature, inv_temperature);
            float4 v__22 = make_float4(lse0, lse0, lse0, lse0);
            *(float2*)(&(__13.x)) = tl::fma2(*(float2*)(&(__14.x)), *(float2*)(&(v__21.x)), *(float2*)(&(v__22.x)));
            *(float2*)(&(__13.z)) = tl::fma2(*(float2*)(&(__14.z)), *(float2*)(&(v__21.z)), *(float2*)(&(v__22.z)));
          *(float4*)(lf_1 + (i_32 * 4)) = __13;
        }
      }
      #pragma unroll
      for (int i_33 = 0; i_33 < 8; ++i_33) {
        float4 __15;
        float4 v__23 = *(float4*)(lf_1 + (i_33 * 4));
        __15.x = expf(v__23.x);
        __15.y = expf(v__23.y);
        __15.z = expf(v__23.z);
        __15.w = expf(v__23.w);
        *(float4*)(pf + (i_33 * 4)) = __15;
      }
      if (0 <= row) {
        #pragma unroll
        for (int i_34 = 0; i_34 < 4; ++i_34) {
          tl::store_global_256(&(*(ulonglong4*)(logprobs + (((((int64_t)i_34) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logprobs_stride))))), *(ulonglong4*)(lf_1 + (i_34 * 8)));
        }
      }
      #pragma unroll
      for (int i_35 = 0; i_35 < 4; ++i_35) {
        float broadcast_var_8 = 0x0p+0f/*0.000000e+00*/;
        ulonglong4 condval_27;
        if (((0 <= draft_row) && (draft_row < pool_rows))) {
          condval_27 = tl::load_global_256(&(*(ulonglong4*)(last_nextn_token_logprobs + (((((int64_t)i_35) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)draft_row) * ((int64_t)last_nextn_llp_stride0))))));
        } else {
          condval_27 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_8, broadcast_var_8), *(unsigned long long*)&make_float2(broadcast_var_8, broadcast_var_8), *(unsigned long long*)&make_float2(broadcast_var_8, broadcast_var_8), *(unsigned long long*)&make_float2(broadcast_var_8, broadcast_var_8));
        }
        *(ulonglong4*)(draft_lf + (i_35 * 8)) = condval_27;
      }
      #pragma unroll
      for (int i_36 = 0; i_36 < 8; ++i_36) {
        float broadcast_var_9 = 0x1.a36e2eb1c432dp-15f/*5.000000e-05*/;
        float broadcast_var_10 = 0x0p+0f/*0.000000e+00*/;
        float4 __16;
          float4 __17;
            float4 v__24 = *(float4*)(pf + (i_36 * 4));
            float4 __18;
            float4 __19;
              float4 v__25 = *(float4*)(draft_lf + (i_36 * 4));
              float4 v__26 = make_float4(broadcast_var_9, broadcast_var_9, broadcast_var_9, broadcast_var_9);
              *(float2*)(&(__19.x)) = tl::sub2(*(float2*)(&(v__25.x)), *(float2*)(&(v__26.x)));
              *(float2*)(&(__19.z)) = tl::sub2(*(float2*)(&(v__25.z)), *(float2*)(&(v__26.z)));
            __18.x = expf(__19.x);
            __18.y = expf(__19.y);
            __18.z = expf(__19.z);
            __18.w = expf(__19.w);
            *(float2*)(&(__17.x)) = tl::sub2(*(float2*)(&(v__24.x)), *(float2*)(&(__18.x)));
            *(float2*)(&(__17.z)) = tl::sub2(*(float2*)(&(v__24.z)), *(float2*)(&(__18.z)));
          float4 v__27 = make_float4(broadcast_var_10, broadcast_var_10, broadcast_var_10, broadcast_var_10);
          *(float2*)(&(__16.x)) = tl::max2(*(float2*)(&(__17.x)), *(float2*)(&(v__27.x)));
          *(float2*)(&(__16.z)) = tl::max2(*(float2*)(&(__17.z)), *(float2*)(&(v__27.z)));
        *(float4*)(pf + (i_36 * 4)) = __16;
      }
      #pragma unroll
      for (int i_37 = 0; i_37 < 8; ++i_37) {
        float broadcast_var_11 = 0x1p+31f/*2.147484e+09*/;
        uint4 __20;
          uint4 v__28 = *(uint4*)(sample_acc_frag + (i_37 * 4));
          uint4 __21;
          float4 __22;
            float4 v__29 = *(float4*)(pf + (i_37 * 4));
            float4 v__30 = make_float4(broadcast_var_11, broadcast_var_11, broadcast_var_11, broadcast_var_11);
            *(float2*)(&(__22.x)) = tl::mul2(*(float2*)(&(v__29.x)), *(float2*)(&(v__30.x)));
            *(float2*)(&(__22.z)) = tl::mul2(*(float2*)(&(v__29.z)), *(float2*)(&(v__30.z)));
          __21.x = (uint)(__22.x);
          __21.y = (uint)(__22.y);
          __21.z = (uint)(__22.z);
          __21.w = (uint)(__22.w);
          __20.x = (v__28.x+__21.x);
          __20.y = (v__28.y+__21.y);
          __20.z = (v__28.z+__21.z);
          __20.w = (v__28.w+__21.w);
        *(uint4*)(sample_acc_frag + (i_37 * 4)) = __20;
      }
    }
  }
  if (row < total_q) {
    if (!((bool)is_reject_sampling)) {
      int condval_28;
      if ((0 <= row)) {
        condval_28 = sample_positions[row];
      } else {
        condval_28 = 0;
      }
      int seq = (condval_28 * 3);
      uint64_t seed = seed_val;
      curand_init(seed, seq, 0, &__random_generator_state_1);
      #pragma unroll
      for (int i_38 = 0; i_38 < 8; ++i_38) {
        *(uint4*)(((uint*)segments) + ((((i_38 >> 1) * 1024) + (((int)threadIdx.x) * 8)) + ((i_38 & 1) * 4))) = *(uint4*)(sample_acc_frag + (i_38 * 4));
      }
      __syncthreads();
      tl::CumSum2D<128, 1, false>::run((&(((uint*)segments)[0])), (&(((uint*)segments)[0])), 4, 1024, 1024, 1024);
      __syncthreads();
      if (((int)threadIdx.x) < 4) {
        ((uint*)totals_5)[((int)threadIdx.x)] = ((uint*)segments)[((((int)threadIdx.x) * 1024) + 1023)];
      }
      __syncthreads();
      tl::CumSum1D<128, false>::run((&(((uint*)totals_5)[0])), (&(((uint*)totals_5)[0])), 4);
      __syncthreads();
      #pragma unroll
      for (int i_39 = 0; i_39 < 8; ++i_39) {
        for (int vec_s = 0; vec_s < 4; ++vec_s) {
          if (1023 < (((i_39 * 512) + (((int)threadIdx.x) * 4)) + vec_s)) {
            ((uint*)segments)[(((i_39 * 512) + (((int)threadIdx.x) * 4)) + vec_s)] = (((uint*)segments)[(((i_39 * 512) + (((int)threadIdx.x) * 4)) + vec_s)] + ((uint*)totals_5)[((i_39 >> 1) - 1)]);
          }
        }
      }
      __syncthreads();
      if (((int)threadIdx.x) < 1) {
        ((int*)offset_s_1)[0] = 0;
      }
      ((uint*)rt_s)[0] = (uint)0;
      ((uint*)rt_s)[1] = ((uint*)segments)[4095];
      bool condition = ((uint)0 < ((uint*)rt_s)[1]);
      device_assert_with_msg(condition, "Cannot sample from an all-zero tensor.\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/fused_sample.py:451 in _fused_sample\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/random_sampling.py:125 in sample_offset\n");
      __syncthreads();
      if (((int)threadIdx.x) == 0) {
        total = ((uint*)rt_s)[1];
        limit = (((~(uint)0) / total) * total);
        rnd = limit;
        while (1) {
          if (!((limit <= rnd))) { break; }
          rnd = curand(&__random_generator_state_1);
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
      uint condval_29;
      if ((0 < k)) {
        condval_29 = ((uint*)segments)[(((int64_t)k) - (int64_t)1)];
      } else {
        condval_29 = (uint)0;
      }
      uint prev_4 = condval_29;
      __syncthreads();
      if ((prev_4 <= r) && (r < ((uint*)segments)[((int64_t)k)])) {
        ((int*)offset_s_1)[0] = k;
      }
      __syncthreads();
      if ((prev_4 <= r) && (r < ((uint*)segments)[((int64_t)k)])) {
        ((uint*)rt_s)[0] = (r - prev_4);
      }
      result = ((int*)offset_s_1)[0];
      offset = result;
      idx = offset;
      if (((int)threadIdx.x) == 0) {
        if (0 <= row) {
          candidate_token_ids[row] = idx;
        }
        if (0 <= row) {
          accept_result_verify[row] = (signed char)1;
        }
        if (0 <= row) {
          accept_probs[row] = 0x1p+0f/*1.000000e+00*/;
        }
      }
    } else {
      if ((bool)is_reject_sampling) {
        if ((bool)accepted_s[0]) {
          residual_mass[0] = (uint)0;
          #pragma unroll
          for (int i_40 = 0; i_40 < 32; ++i_40) {
            residual_mass[0] = (residual_mass[0] + sample_acc_frag[i_40]);
          }
          residual_mass[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(residual_mass[0], (&(((uint*)workspace_2)[0])));
          if (((int)threadIdx.x) < 1) {
            residual_mass_result[0] = residual_mass[0];
          }
          if (((int)threadIdx.x) == 0) {
            if (0 <= row) {
              accept_probs[row] = max((0x1p+0f/*1.000000e+00*/ - (((float)residual_mass_result[0]) / 0x1p+31f/*2.147484e+09*/)), 0x0p+0f/*0.000000e+00*/);
            }
          }
        } else {
          int condval_30;
          if ((0 <= row)) {
            condval_30 = sample_positions[row];
          } else {
            condval_30 = 0;
          }
          int seq_1 = ((condval_30 * 3) + 1);
          uint64_t seed_1 = seed_val;
          curand_init(seed_1, seq_1, 0, &__random_generator_state_2);
          #pragma unroll
          for (int i_41 = 0; i_41 < 8; ++i_41) {
            *(uint4*)(((uint*)segments_3) + ((((i_41 >> 1) * 1024) + (((int)threadIdx.x) * 8)) + ((i_41 & 1) * 4))) = *(uint4*)(sample_acc_frag + (i_41 * 4));
          }
          __syncthreads();
          tl::CumSum2D<128, 1, false>::run((&(((uint*)segments_3)[0])), (&(((uint*)segments_3)[0])), 4, 1024, 1024, 1024);
          __syncthreads();
          if (((int)threadIdx.x) < 4) {
            ((uint*)totals_4)[((int)threadIdx.x)] = ((uint*)segments_3)[((((int)threadIdx.x) * 1024) + 1023)];
          }
          __syncthreads();
          tl::CumSum1D<128, false>::run((&(((uint*)totals_4)[0])), (&(((uint*)totals_4)[0])), 4);
          __syncthreads();
          #pragma unroll
          for (int i_42 = 0; i_42 < 8; ++i_42) {
            for (int vec_s_1 = 0; vec_s_1 < 4; ++vec_s_1) {
              if (1023 < (((i_42 * 512) + (((int)threadIdx.x) * 4)) + vec_s_1)) {
                ((uint*)segments_3)[(((i_42 * 512) + (((int)threadIdx.x) * 4)) + vec_s_1)] = (((uint*)segments_3)[(((i_42 * 512) + (((int)threadIdx.x) * 4)) + vec_s_1)] + ((uint*)totals_4)[((i_42 >> 1) - 1)]);
              }
            }
          }
          __syncthreads();
          if (((int)threadIdx.x) < 1) {
            ((int*)offset_s)[0] = 0;
          }
          ((uint*)rt_s_rej)[0] = (uint)0;
          ((uint*)rt_s_rej)[1] = ((uint*)segments_3)[4095];
          __syncthreads();
          if (((int)threadIdx.x) == 0) {
            total_1 = max(((uint*)rt_s_rej)[1], (uint)1);
            limit_1 = (((~(uint)0) / total_1) * total_1);
            rnd_1 = limit_1;
            while (1) {
              if (!((limit_1 <= rnd_1))) { break; }
              rnd_1 = curand(&__random_generator_state_2);
            }
            ((uint*)r_s_1)[0] = (rnd_1 % total_1);
          }
          __syncthreads();
          r_1 = ((uint*)r_s_1)[0];
          slot_1 = 0;
          #pragma unroll
          for (int level_1 = 0; level_1 < 5; ++level_1) {
            int probe_1 = ((((slot_1 * 128) + ((1 << (4 - level_1)) * 128)) + ((int)threadIdx.x)) - 128);
            if (((uint*)segments_3)[((int64_t)probe_1)] <= r_1) {
              slot_1 = (slot_1 + (1 << (4 - level_1)));
            }
          }
          int k_1 = ((slot_1 * 128) + ((int)threadIdx.x));
          uint condval_31;
          if ((0 < k_1)) {
            condval_31 = ((uint*)segments_3)[(((int64_t)k_1) - (int64_t)1)];
          } else {
            condval_31 = (uint)0;
          }
          uint prev_5 = condval_31;
          __syncthreads();
          if ((prev_5 <= r_1) && (r_1 < ((uint*)segments_3)[((int64_t)k_1)])) {
            ((int*)offset_s)[0] = k_1;
          }
          __syncthreads();
          if ((prev_5 <= r_1) && (r_1 < ((uint*)segments_3)[((int64_t)k_1)])) {
            ((uint*)rt_s_rej)[0] = (r_1 - prev_5);
          }
          result_1 = ((int*)offset_s)[0];
          offset_rej = result_1;
          idx_rej = offset_rej;
          if (((uint*)rt_s_rej)[1] == (uint)0) {
            max_prob_tid_seed[0] = 4096;
            max_prob_tid[0] = 2147483647;
          }
          if (((uint*)rt_s_rej)[1] == (uint)0) {
            #pragma unroll
            for (int i_43 = 0; i_43 < 4; ++i_43) {
              float broadcast_var_12 = 0x0p+0f/*0.000000e+00*/;
              ulonglong4 condval_32;
              if ((0 <= row)) {
                condval_32 = tl::load_global_256(&(*(ulonglong4*)(logits + (((((int64_t)i_43) * (int64_t)1024) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (((int64_t)row) * ((int64_t)logits_stride))))));
              } else {
                condval_32 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var_12, broadcast_var_12), *(unsigned long long*)&make_float2(broadcast_var_12, broadcast_var_12), *(unsigned long long*)&make_float2(broadcast_var_12, broadcast_var_12), *(unsigned long long*)&make_float2(broadcast_var_12, broadcast_var_12));
              }
              *(ulonglong4*)(fallback_logits + (i_43 * 8)) = condval_32;
            }
            #pragma unroll
            for (int i_44 = 0; i_44 < 32; ++i_44) {
              if (fallback_logits[i_44] == max_v) {
                max_prob_tid[0] = min(max_prob_tid[0], ((((i_44 >> 3) * 1024) + (((int)threadIdx.x) * 8)) + (i_44 & 7)));
              }
            }
          }
          __syncthreads();
          if (((uint*)rt_s_rej)[1] == (uint)0) {
            max_prob_tid[0] = tl::AllReduce<tl::MinOp, 128, 1, 0, tl::NamedBarrier<128>>::run(max_prob_tid[0], (&(((int*)workspace_3)[0])));
            max_prob_tid[0] = min(max_prob_tid[0], max_prob_tid_seed[0]);
            max_prob_tid_result[0] = max_prob_tid[0];
          }
          __syncthreads();
          if (((uint*)rt_s_rej)[1] == (uint)0) {
            bool condition_1 = (max_prob_tid_result[0] < 4096);
            device_assert_with_msg(condition_1, "Invalid zero-residual fallback token.\n  at <export-root>\/w4bcd_tools\/pkg\/deepinfer\/model_executor\/layers\/tilelang_ops\/cuda\/fused_sample.py:517 in _fused_sample\n");
            idx_rej = max_prob_tid_result[0];
          }
          if (((int)threadIdx.x) == 0) {
            if (0 <= row) {
              candidate_token_ids[row] = idx_rej;
            }
            if (0 <= row) {
              accept_probs[row] = max((0x1p+0f/*1.000000e+00*/ - (((float)((uint*)rt_s_rej)[1]) / 0x1p+31f/*2.147484e+09*/)), 0x0p+0f/*0.000000e+00*/);
            }
          }
        }
      }
    }
  }
}

