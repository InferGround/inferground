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

extern "C" __global__ void _compute_seqlens_q_by_confidence_rates_kernel(float* cum_rates, const float* prev_confidence_rates, const int* remap, int n_prev_seq, int num_seqs);
extern "C" __global__ void _compute_seqlens_q_by_confidence_rates_kernel_1(const float* cum_rates, int* seqlens_q, int num_seqs, int total_q);
extern "C" __global__ void __launch_bounds__(128, 1) _compute_seqlens_q_by_confidence_rates_kernel(float* cum_rates, const float* prev_confidence_rates, const int* remap, int n_prev_seq, int num_seqs) {
  float acc = 0x0p+0f/*0.000000e+00*/;
  acc = 0x1p+0f/*1.000000e+00*/;
  cudaGridDependencySynchronize();
  int prev_idx = remap[((int64_t)((int)blockIdx.x))];
  if (prev_idx == -1) {
    acc = 0x0p+0f/*0.000000e+00*/;
  }
  for (int j = 0; j < 3; ++j) {
    if (prev_idx != -1) {
      float condval;
      if (((prev_idx < n_prev_seq) && (0 <= prev_idx))) {
        condval = prev_confidence_rates[((((int64_t)prev_idx) * (int64_t)3) + ((int64_t)j))];
      } else {
        condval = 0x0p+0f/*0.000000e+00*/;
      }
      acc = (acc * condval);
    }
    cum_rates[((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)j))] = acc;
  }
}

extern "C" __global__ void __launch_bounds__(128, 1) _compute_seqlens_q_by_confidence_rates_kernel_1(const float* cum_rates, int* seqlens_q, int num_seqs, int total_q) {
  float my_rates[3];
  int rank_reducer[3];
  int other_seq = 0;
  int other_pos = 0;
  float other_rate = 0x0p+0f/*0.000000e+00*/;
  int my_flat_idx = 0;
  int beats = 0;
  extern __shared__ __align__(1024) int workspace[];
  int rank_reducer_result[3];
  int extra_budget = 0;
  int num_tokens = 0;
  cudaGridDependencySynchronize();
  for (int j = 0; j < 3; ++j) {
    my_rates[j] = cum_rates[((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)j))];
  }
  #pragma unroll
  for (int i = 0; i < 3; ++i) {
    rank_reducer[i] = 0;
  }
  for (int i_1 = 0; i_1 < ((((num_seqs * 3) - 1) >> 7) + 1); ++i_1) {
    if (((i_1 * 128) + ((int)threadIdx.x)) < (num_seqs * 3)) {
      other_seq = (((i_1 * 128) + ((int)threadIdx.x)) / 3);
      other_pos = (((i_1 * 128) + ((int)threadIdx.x)) % 3);
      float condval;
      if (((((0 <= other_pos) && (other_pos < 3)) && (0 <= other_seq)) && (other_seq < num_seqs))) {
        condval = cum_rates[((((int64_t)other_seq) * (int64_t)3) + ((int64_t)other_pos))];
      } else {
        condval = 0x0p+0f/*0.000000e+00*/;
      }
      other_rate = condval;
      #pragma unroll
      for (int j_1 = 0; j_1 < 3; ++j_1) {
        my_flat_idx = ((((int)blockIdx.x) * 3) + j_1);
        beats = 0;
        if (my_rates[j_1] < other_rate) {
          beats = 1;
        }
        if ((other_rate == my_rates[j_1]) && (((i_1 * 128) + ((int)threadIdx.x)) < my_flat_idx)) {
          beats = 1;
        }
        rank_reducer[j_1] = (rank_reducer[j_1] + beats);
      }
    }
  }
  for (int __finred_0 = 0; __finred_0 < 3; ++__finred_0) {
    __syncthreads();
    rank_reducer[__finred_0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(rank_reducer[__finred_0], (&(workspace[0])));
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 3; ++i_2) {
    rank_reducer_result[i_2] = rank_reducer[i_2];
  }
  extra_budget = (total_q - num_seqs);
  num_tokens = 0;
  for (int j_2 = 0; j_2 < 3; ++j_2) {
    if (rank_reducer_result[j_2] < extra_budget) {
      num_tokens = (num_tokens + 1);
    }
  }
  seqlens_q[((int64_t)((int)blockIdx.x))] = (num_tokens + 1);
}

