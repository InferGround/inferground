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

extern "C" __global__ void _get_accept_result_kernel(signed char* accept_out, const int* candidate_token_ids, const int* draft_token_ids_pool, const int* ftp, const int* golden, signed char* is_final_out, const signed char* is_verify, const signed char* raw_accept, const int* read_rows, const int* row_to_req, int* token_ids_out, int pool_rows, int req_cnt, int total_q);
extern "C" __global__ void __launch_bounds__(32, 1) _get_accept_result_kernel(signed char* accept_out, const int* candidate_token_ids, const int* draft_token_ids_pool, const int* ftp, const int* golden, signed char* is_final_out, const signed char* is_verify, const signed char* raw_accept, const int* read_rows, const int* row_to_req, int* token_ids_out, int pool_rows, int req_cnt, int total_q) {
  signed char accept = (signed char)0;
  int token = 0;
  int golden_token = 0;
  int draft_row = 0;
  int req = 0;
  int start = 0;
  signed char alive = (signed char)0;
  int prev = 0;
  signed char prev_accept = (signed char)0;
  int prev_golden = 0;
  int prev_draft_row = 0;
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 32) + ((int)threadIdx.x)) < total_q) {
    accept = ((signed char)((bool)raw_accept[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))]));
    token = candidate_token_ids[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))];
    golden_token = golden[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))];
    if (golden_token != -1) {
      draft_row = read_rows[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))];
    }
    if (golden_token != -1) {
      int condval;
      if (((0 <= draft_row) && (draft_row < pool_rows))) {
        condval = draft_token_ids_pool[draft_row];
      } else {
        condval = 0;
      }
      accept = ((signed char)(golden_token == condval));
    }
    if (golden_token != -1) {
      token = golden_token;
    }
    req = row_to_req[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))];
    int condval_1;
    if (((0 <= req) && (req < req_cnt))) {
      condval_1 = ftp[req];
    } else {
      condval_1 = 0;
    }
    start = condval_1;
    alive = (signed char)1;
    prev = start;
    while (1) {
      if (!((((bool)alive) && (prev < ((((int)blockIdx.x) * 32) + ((int)threadIdx.x)))))) { break; }
      bool condval_2;
      if (((0 <= prev) && (prev < total_q))) {
        condval_2 = ((bool)raw_accept[prev]);
      } else {
        condval_2 = (bool)0;
      }
      prev_accept = ((signed char)condval_2);
      int condval_3;
      if (((0 <= prev) && (prev < total_q))) {
        condval_3 = golden[prev];
      } else {
        condval_3 = 0;
      }
      prev_golden = condval_3;
      if (prev_golden != -1) {
        int condval_4;
        if (((0 <= prev) && (prev < total_q))) {
          condval_4 = read_rows[prev];
        } else {
          condval_4 = 0;
        }
        prev_draft_row = condval_4;
      }
      if (prev_golden != -1) {
        int condval_5;
        if (((0 <= prev_draft_row) && (prev_draft_row < pool_rows))) {
          condval_5 = draft_token_ids_pool[prev_draft_row];
        } else {
          condval_5 = 0;
        }
        prev_accept = ((signed char)(prev_golden == condval_5));
      }
      bool condval_6;
      if (((0 <= prev) && (prev < total_q))) {
        condval_6 = ((bool)is_verify[prev]);
      } else {
        condval_6 = (bool)0;
      }
      alive = ((signed char)(condval_6 && ((bool)prev_accept)));
      prev = (prev + 1);
    }
    token_ids_out[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))] = token;
    accept_out[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))] = ((signed char)((((bool)alive) && ((bool)is_verify[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))])) && ((bool)accept)));
    is_final_out[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))] = ((signed char)(((bool)alive) && (!((bool)is_verify[((((int64_t)((int)blockIdx.x)) * (int64_t)32) + ((int64_t)((int)threadIdx.x)))]) || !((bool)accept))));
  }
}

