#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/atomic.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _finalize_verification_kernel(float* batch_confidence_error, int* num_generated_tokens, int* num_verified_tokens);
extern "C" __global__ void _finalize_verification_kernel_1(const float* accept_probs, float* batch_confidence_error, const float* confidence_pool, const signed char* effective_accept, const int* effective_token_ids, signed char* emitted_stop_token, const int* ftp, const signed char* is_final_input, const signed char* is_verify, int* last_valid_offset, const int* mtp_info_read_rows, int* num_generated_tokens, int* num_verified_tokens, const int* row_to_req, float* sampled_sum_smaller_probs, int* sampled_token_ids, float* sampled_token_logprobs, float* sampled_top_logprobs, int* sampled_top_token_ids, const int* stop_token_ids, const float* sum_smaller_probs, const float* token_logprobs, const float* top_logprobs, const int* top_token_ids, float* verified_sum_smaller_probs, int* verified_token_ids, float* verified_token_logprobs, float* verified_top_logprobs, int* verified_top_token_ids, int confidence_pool_rows, int req_cnt, int top_logprobs_stride, int top_token_ids_stride, int topk_n, int total_q);
extern "C" __global__ void __launch_bounds__(32, 1) _finalize_verification_kernel(float* batch_confidence_error, int* num_generated_tokens, int* num_verified_tokens) {
  cudaGridDependencySynchronize();
  if (((int)threadIdx.x) < 3) {
    num_generated_tokens[((int)threadIdx.x)] = 0;
    num_verified_tokens[((int)threadIdx.x)] = 0;
  }
  if (((int)threadIdx.x) == 0) {
    batch_confidence_error[0] = 0x0p+0f/*0.000000e+00*/;
  }
}

extern "C" __global__ void __launch_bounds__(128, 1) _finalize_verification_kernel_1(const float* accept_probs, float* batch_confidence_error, const float* confidence_pool, const signed char* effective_accept, const int* effective_token_ids, signed char* emitted_stop_token, const int* ftp, const signed char* is_final_input, const signed char* is_verify, int* last_valid_offset, const int* mtp_info_read_rows, int* num_generated_tokens, int* num_verified_tokens, const int* row_to_req, float* sampled_sum_smaller_probs, int* sampled_token_ids, float* sampled_token_logprobs, float* sampled_top_logprobs, int* sampled_top_token_ids, const int* stop_token_ids, const float* sum_smaller_probs, const float* token_logprobs, const float* top_logprobs, const int* top_token_ids, float* verified_sum_smaller_probs, int* verified_token_ids, float* verified_token_logprobs, float* verified_top_logprobs, int* verified_top_token_ids, int confidence_pool_rows, int req_cnt, int top_logprobs_stride, int top_token_ids_stride, int topk_n, int total_q) {
  int req = 0;
  signed char accepted = (signed char)0;
  signed char is_final = (signed char)0;
  int step = 0;
  signed char stop_hit = (signed char)0;
  int scan_token = 0;
  float lp = 0x0p+0f/*0.000000e+00*/;
  int token_id = 0;
  cudaGridDependencySynchronize();
  req = row_to_req[((int64_t)((int)blockIdx.x))];
  accepted = ((signed char)((bool)effective_accept[((int64_t)((int)blockIdx.x))]));
  is_final = ((signed char)((bool)is_final_input[((int64_t)((int)blockIdx.x))]));
  if (((int)threadIdx.x) == 0) {
    int condval;
    if (((0 <= req) && (req < req_cnt))) {
      condval = ftp[req];
    } else {
      condval = 0;
    }
    step = (((int)blockIdx.x) - condval);
    verified_token_ids[((int64_t)((int)blockIdx.x))] = (((bool)accepted) ? effective_token_ids[((int64_t)((int)blockIdx.x))] : -1);
    verified_token_logprobs[((int64_t)((int)blockIdx.x))] = (((bool)accepted) ? token_logprobs[((int64_t)((int)blockIdx.x))] : 0x0p+0f/*0.000000e+00*/);
    verified_sum_smaller_probs[((int64_t)((int)blockIdx.x))] = (((bool)accepted) ? sum_smaller_probs[((int64_t)((int)blockIdx.x))] : 0x0p+0f/*0.000000e+00*/);
    if (((bool)accepted) && (step < 3)) {
      if (0 <= step) {
        if (step < 3) {
          AtomicAdd((&(num_generated_tokens[step])), 1);
        }
      }
    }
    if ((bool)is_verify[((int64_t)((int)blockIdx.x))]) {
      if (0 <= step) {
        AtomicAdd((&(num_verified_tokens[min(step, 2)])), 1);
      }
    }
    if ((bool)is_verify[((int64_t)((int)blockIdx.x))]) {
      if (0 <= mtp_info_read_rows[((int64_t)((int)blockIdx.x))]) {
        if (mtp_info_read_rows[((int64_t)((int)blockIdx.x))] < confidence_pool_rows) {
          AtomicAdd((&(batch_confidence_error[0])), fabsf((accept_probs[((int64_t)((int)blockIdx.x))] - confidence_pool[mtp_info_read_rows[((int64_t)((int)blockIdx.x))]])));
        }
      }
    }
    if ((bool)is_final) {
      if (0 <= req) {
        if (req < req_cnt) {
          last_valid_offset[req] = step;
        }
      }
    }
    if ((bool)is_final) {
      if (0 <= req) {
        if (req < req_cnt) {
          sampled_token_ids[req] = effective_token_ids[((int64_t)((int)blockIdx.x))];
        }
      }
    }
    if ((bool)is_final) {
      if (0 <= req) {
        if (req < req_cnt) {
          sampled_token_logprobs[req] = token_logprobs[((int64_t)((int)blockIdx.x))];
        }
      }
    }
    if ((bool)is_final) {
      if (0 <= req) {
        if (req < req_cnt) {
          sampled_sum_smaller_probs[req] = sum_smaller_probs[((int64_t)((int)blockIdx.x))];
        }
      }
    }
    if ((bool)is_final) {
      stop_hit = (signed char)0;
    }
    if ((bool)is_final) {
      for (int scan = 0; scan < 4; ++scan) {
        if (scan <= step) {
          int condval_2;
          if (((0 <= req) && (req < req_cnt))) {
            condval_2 = ftp[req];
          } else {
            condval_2 = 0;
          }
          int condval_3;
          if (((0 <= req) && (req < req_cnt))) {
            condval_3 = ftp[req];
          } else {
            condval_3 = 0;
          }
          int condval_1;
          if (((0 <= (condval_2 + scan)) && ((condval_3 + scan) < total_q))) {
            int64_t condval_4;
            if ((((int64_t)0 <= ((int64_t)req)) && (((int64_t)req) < ((int64_t)req_cnt)))) {
              condval_4 = ((int64_t)ftp[req]);
            } else {
              condval_4 = (int64_t)0;
            }
            int64_t condval_5;
            if ((((int64_t)0 <= ((int64_t)req)) && (((int64_t)req) < ((int64_t)req_cnt)))) {
              condval_5 = ((int64_t)ftp[req]);
            } else {
              condval_5 = (int64_t)0;
            }
            condval_1 = effective_token_ids[(condval_5 + ((int64_t)scan))];
          } else {
            condval_1 = 0;
          }
          scan_token = condval_1;
        }
        if (scan <= step) {
          for (int stop_idx = 0; stop_idx < 2; ++stop_idx) {
            int condval_6;
            if (((0 <= req) && (req < req_cnt))) {
              condval_6 = stop_token_ids[((((int64_t)req) * (int64_t)2) + ((int64_t)stop_idx))];
            } else {
              condval_6 = 0;
            }
            stop_hit = ((signed char)(((bool)stop_hit) || (scan_token == condval_6)));
          }
        }
      }
    }
    if ((bool)is_final) {
      if (0 <= req) {
        if (req < req_cnt) {
          emitted_stop_token[req] = ((signed char)((bool)stop_hit));
        }
      }
    }
  }
  for (int tile = 0; tile < ((topk_n + 511) >> 9); ++tile) {
    #pragma unroll
    for (int element = 0; element < 4; ++element) {
      if ((((tile * 512) + (element * 128)) + ((int)threadIdx.x)) < topk_n) {
        lp = 0x0p+0f/*0.000000e+00*/;
        token_id = 0;
        if (((bool)accepted) || ((bool)is_final)) {
          lp = top_logprobs[((((((int64_t)tile) * (int64_t)512) + (((int64_t)element) * (int64_t)128)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)top_logprobs_stride))) + ((int64_t)((int)threadIdx.x)))];
        }
        if (((bool)accepted) || ((bool)is_final)) {
          token_id = top_token_ids[((((((int64_t)tile) * (int64_t)512) + (((int64_t)element) * (int64_t)128)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)top_token_ids_stride))) + ((int64_t)((int)threadIdx.x)))];
        }
        verified_top_logprobs[((((((int64_t)tile) * (int64_t)512) + (((int64_t)element) * (int64_t)128)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)topk_n))) + ((int64_t)((int)threadIdx.x)))] = (((bool)accepted) ? lp : 0x0p+0f/*0.000000e+00*/);
        verified_top_token_ids[((((((int64_t)tile) * (int64_t)512) + (((int64_t)element) * (int64_t)128)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)topk_n))) + ((int64_t)((int)threadIdx.x)))] = (((bool)accepted) ? token_id : 0);
        if ((bool)is_final) {
          if (0 <= req) {
            if (req < req_cnt) {
              sampled_top_logprobs[((((((int64_t)tile) * (int64_t)512) + (((int64_t)element) * (int64_t)128)) + (((int64_t)req) * ((int64_t)topk_n))) + ((int64_t)((int)threadIdx.x)))] = lp;
            }
          }
        }
        if ((bool)is_final) {
          if (0 <= req) {
            if (req < req_cnt) {
              sampled_top_token_ids[((((((int64_t)tile) * (int64_t)512) + (((int64_t)element) * (int64_t)128)) + (((int64_t)req) * ((int64_t)topk_n))) + ((int64_t)((int)threadIdx.x)))] = token_id;
            }
          }
        }
      }
    }
  }
}

