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
  if (prev_idx != -1) {
    float condval;
    if (((prev_idx < n_prev_seq) && (0 <= prev_idx))) {
      condval = prev_confidence_rates[((int64_t)prev_idx)];
    } else {
      condval = 0x0p+0f/*0.000000e+00*/;
    }
    acc = (acc * condval);
  }
  cum_rates[((int64_t)((int)blockIdx.x))] = acc;
}

extern "C" __global__ void __launch_bounds__(128, 1) _compute_seqlens_q_by_confidence_rates_kernel_1(const float* cum_rates, int* seqlens_q, int num_seqs, int total_q) {
  float my_rates[1];
  int rank_reducer[1];
  int other_seq = 0;
  int other_pos = 0;
  float other_rate = 0x0p+0f/*0.000000e+00*/;
  int my_flat_idx = 0;
  int beats = 0;
  extern __shared__ __align__(1024) int workspace[];
  int rank_reducer_result[1];
  int extra_budget = 0;
  int num_tokens = 0;
  cudaGridDependencySynchronize();
  my_rates[0] = cum_rates[((int64_t)((int)blockIdx.x))];
  rank_reducer[0] = 0;
  for (int i = 0; i < (((num_seqs - 1) >> 7) + 1); ++i) {
    if (((i * 128) + ((int)threadIdx.x)) < num_seqs) {
      other_seq = ((i * 128) + ((int)threadIdx.x));
      other_pos = 0;
      float condval;
      if (((((0 <= other_pos) && (other_pos < 1)) && (0 <= other_seq)) && (other_seq < num_seqs))) {
        condval = cum_rates[(other_seq + other_pos)];
      } else {
        condval = 0x0p+0f/*0.000000e+00*/;
      }
      other_rate = condval;
      my_flat_idx = ((int)blockIdx.x);
      beats = 0;
      if (my_rates[0] < other_rate) {
        beats = 1;
      }
      if ((other_rate == my_rates[0]) && (((i * 128) + ((int)threadIdx.x)) < my_flat_idx)) {
        beats = 1;
      }
      rank_reducer[0] = (rank_reducer[0] + beats);
    }
  }
  rank_reducer[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(rank_reducer[0], (&(workspace[0])));
  rank_reducer_result[0] = rank_reducer[0];
  extra_budget = (total_q - num_seqs);
  num_tokens = 0;
  if (rank_reducer_result[0] < extra_budget) {
    num_tokens = (num_tokens + 1);
  }
  seqlens_q[((int64_t)((int)blockIdx.x))] = (num_tokens + 1);
}

