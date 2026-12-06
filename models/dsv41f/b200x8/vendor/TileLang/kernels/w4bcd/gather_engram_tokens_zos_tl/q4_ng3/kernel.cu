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

extern "C" __global__ void _gather_engram_tokens_zos_kernel(const int* cu_seqlens_q, const int* curr_fresh, const int* lookup_table, int* out_ngram_token_ids, const int* prev_num_accepted_tokens, const int* prev_predict_token_ids, const int* prev_sampled_token_ids, const int* remap, const int* seqlens_q, const int* win_compressed, int n_seq, int prev_n_seq, int total_q, int vocab);
extern "C" __global__ void __launch_bounds__(32, 1) _gather_engram_tokens_zos_kernel(const int* cu_seqlens_q, const int* curr_fresh, const int* lookup_table, int* out_ngram_token_ids, const int* prev_num_accepted_tokens, const int* prev_predict_token_ids, const int* prev_sampled_token_ids, const int* remap, const int* seqlens_q, const int* win_compressed, int n_seq, int prev_n_seq, int total_q, int vocab) {
  signed char hit_image = (signed char)0;
  int token = 0;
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
  int condval_1;
  if ((0 <= pidx)) {
    int condval_2;
    if ((pidx < prev_n_seq)) {
      condval_2 = prev_num_accepted_tokens[((int64_t)pidx)];
    } else {
      condval_2 = 0;
    }
    condval_1 = (3 - condval_2);
  } else {
    condval_1 = 3;
  }
  int nr = condval_1;
  if (((int)threadIdx.x) < 4) {
    if (((int)threadIdx.x) < sq) {
      hit_image = (signed char)0;
      for (int r = 0; r < 3; ++r) {
        if ((bool)hit_image) {
          if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
            out_ngram_token_ids[(((((int64_t)q_base) * (int64_t)3) + (((int64_t)((int)threadIdx.x)) * (int64_t)3)) + ((int64_t)r))] = 128;
          }
        } else {
          if (r <= ((int)threadIdx.x)) {
            if (0 <= pidx) {
              if ((((int)threadIdx.x) - r) == 0) {
                int condval_4;
                if ((pidx < prev_n_seq)) {
                  condval_4 = prev_sampled_token_ids[((int64_t)pidx)];
                } else {
                  condval_4 = 0;
                }
                int condval_5;
                if ((pidx < prev_n_seq)) {
                  condval_5 = prev_sampled_token_ids[((int64_t)pidx)];
                } else {
                  condval_5 = 0;
                }
                int condval_3;
                if (((0 <= condval_4) && (condval_5 < vocab))) {
                  int64_t condval_6;
                  if ((((int64_t)pidx) < ((int64_t)prev_n_seq))) {
                    condval_6 = ((int64_t)prev_sampled_token_ids[((int64_t)pidx)]);
                  } else {
                    condval_6 = (int64_t)0;
                  }
                  int64_t condval_7;
                  if ((((int64_t)pidx) < ((int64_t)prev_n_seq))) {
                    condval_7 = ((int64_t)prev_sampled_token_ids[((int64_t)pidx)]);
                  } else {
                    condval_7 = (int64_t)0;
                  }
                  condval_3 = lookup_table[condval_7];
                } else {
                  condval_3 = 0;
                }
                token = condval_3;
              } else {
                int condval_9;
                if ((pidx < prev_n_seq)) {
                  condval_9 = prev_predict_token_ids[((((((int64_t)pidx) * (int64_t)3) + ((int64_t)((int)threadIdx.x))) - ((int64_t)r)) - (int64_t)1)];
                } else {
                  condval_9 = 0;
                }
                int condval_10;
                if ((pidx < prev_n_seq)) {
                  condval_10 = prev_predict_token_ids[((((((int64_t)pidx) * (int64_t)3) + ((int64_t)((int)threadIdx.x))) - ((int64_t)r)) - (int64_t)1)];
                } else {
                  condval_10 = 0;
                }
                int condval_8;
                if (((0 <= condval_9) && (condval_10 < vocab))) {
                  int64_t condval_11;
                  if ((((int64_t)pidx) < ((int64_t)prev_n_seq))) {
                    condval_11 = ((int64_t)prev_predict_token_ids[((((((int64_t)pidx) * (int64_t)3) + ((int64_t)((int)threadIdx.x))) - ((int64_t)r)) - (int64_t)1)]);
                  } else {
                    condval_11 = (int64_t)0;
                  }
                  int64_t condval_12;
                  if ((((int64_t)pidx) < ((int64_t)prev_n_seq))) {
                    condval_12 = ((int64_t)prev_predict_token_ids[((((((int64_t)pidx) * (int64_t)3) + ((int64_t)((int)threadIdx.x))) - ((int64_t)r)) - (int64_t)1)]);
                  } else {
                    condval_12 = (int64_t)0;
                  }
                  condval_8 = lookup_table[condval_12];
                } else {
                  condval_8 = 0;
                }
                token = condval_8;
              }
            } else {
              token = curr_fresh[(((((int64_t)((int)blockIdx.x)) * (int64_t)4) + ((int64_t)((int)threadIdx.x))) - ((int64_t)r))];
            }
          } else {
            int condval_13;
            if (((((((int)threadIdx.x) - nr) - r) < 0) && (-5 <= ((((int)threadIdx.x) - nr) - r)))) {
              condval_13 = win_compressed[(((((((int64_t)((int)blockIdx.x)) * (int64_t)5) + ((int64_t)((int)threadIdx.x))) + (int64_t)5) - ((int64_t)nr)) - ((int64_t)r))];
            } else {
              condval_13 = 0;
            }
            token = condval_13;
          }
          if (token == -100) {
            hit_image = (signed char)1;
            if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
              out_ngram_token_ids[(((((int64_t)q_base) * (int64_t)3) + (((int64_t)((int)threadIdx.x)) * (int64_t)3)) + ((int64_t)r))] = 128;
            }
          } else {
            if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
              out_ngram_token_ids[(((((int64_t)q_base) * (int64_t)3) + (((int64_t)((int)threadIdx.x)) * (int64_t)3)) + ((int64_t)r))] = token;
            }
          }
        }
      }
    }
  }
}

