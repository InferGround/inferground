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

extern "C" __global__ void _gather_input_ids_zos_kernel(const int* cu_seqlens_q, const int* fresh_tokens, int* out_input_ids, const int* prev_predict_token_ids, const int* prev_sampled_token_ids, const int* remap, const int* seqlens_q, int n_seq, int prev_n_seq, int total_q);
extern "C" __global__ void __launch_bounds__(128, 1) _gather_input_ids_zos_kernel(const int* cu_seqlens_q, const int* fresh_tokens, int* out_input_ids, const int* prev_predict_token_ids, const int* prev_sampled_token_ids, const int* remap, const int* seqlens_q, int n_seq, int prev_n_seq, int total_q) {
  cudaGridDependencySynchronize();
  int sq = seqlens_q[((int64_t)((int)blockIdx.x))];
  int condval;
  if ((((int)blockIdx.x) == 0)) {
    condval = 0;
  } else {
    condval = cu_seqlens_q[(((int64_t)((int)blockIdx.x)) - (int64_t)1)];
  }
  int q_base = condval;
  int pidx = remap[((int64_t)((int)blockIdx.x))];
  if (((int)threadIdx.x) < 4) {
    if (((int)threadIdx.x) < sq) {
      if (0 <= pidx) {
        if (((int)threadIdx.x) == 0) {
          if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
            int condval_1;
            if ((pidx < prev_n_seq)) {
              condval_1 = prev_sampled_token_ids[((int64_t)pidx)];
            } else {
              condval_1 = 0;
            }
            out_input_ids[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = condval_1;
          }
        } else {
          if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
            int condval_2;
            if ((pidx < prev_n_seq)) {
              condval_2 = prev_predict_token_ids[(((((int64_t)pidx) * (int64_t)3) + ((int64_t)((int)threadIdx.x))) - (int64_t)1)];
            } else {
              condval_2 = 0;
            }
            out_input_ids[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = condval_2;
          }
        }
      } else {
        if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
          out_input_ids[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = fresh_tokens[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + ((int64_t)((int)threadIdx.x)))];
        }
      }
    }
  }
}

