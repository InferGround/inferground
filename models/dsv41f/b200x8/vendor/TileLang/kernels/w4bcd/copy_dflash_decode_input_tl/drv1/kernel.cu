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

extern "C" __global__ void _copy_dflash_decode_input_kernel(int* dst_first_token_positions, int* dst_golden_tokens, int* dst_last_valid_offset, int* dst_mtp_info_write_slots, int* dst_sample_positions, uint64_t* dst_seq_seeds, float* dst_temperatures, int* dst_top_ks, float* dst_top_ps, const int* padding_first_token_positions, const int* padding_golden_tokens, const int* padding_last_valid_offset, const int* padding_mtp_info_write_slots, const int* padding_sample_positions, const uint64_t* padding_seq_seeds, const float* padding_temperatures, const int* padding_top_ks, const float* padding_top_ps, const int* src_first_token_positions, const int* src_golden_tokens, const int* src_last_valid_offset, const int* src_mtp_info_write_slots, const int* src_sample_positions, const uint64_t* src_seq_seeds, const float* src_temperatures, const int* src_top_ks, const float* src_top_ps, int dst_req_cnt, int padding_req_cnt, int src_req_cnt);
extern "C" __global__ void __launch_bounds__(128, 1) _copy_dflash_decode_input_kernel(int* dst_first_token_positions, int* dst_golden_tokens, int* dst_last_valid_offset, int* dst_mtp_info_write_slots, int* dst_sample_positions, uint64_t* dst_seq_seeds, float* dst_temperatures, int* dst_top_ks, float* dst_top_ps, const int* padding_first_token_positions, const int* padding_golden_tokens, const int* padding_last_valid_offset, const int* padding_mtp_info_write_slots, const int* padding_sample_positions, const uint64_t* padding_seq_seeds, const float* padding_temperatures, const int* padding_top_ks, const float* padding_top_ps, const int* src_first_token_positions, const int* src_golden_tokens, const int* src_last_valid_offset, const int* src_mtp_info_write_slots, const int* src_sample_positions, const uint64_t* src_seq_seeds, const float* src_temperatures, const int* src_top_ks, const float* src_top_ps, int dst_req_cnt, int padding_req_cnt, int src_req_cnt) {
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) < dst_req_cnt) {
    if (((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) < src_req_cnt) {
      dst_first_token_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_first_token_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_last_valid_offset[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_last_valid_offset[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_golden_tokens[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_golden_tokens[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_sample_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_sample_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_temperatures[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_temperatures[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_top_ps[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_top_ps[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_top_ks[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_top_ks[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_seq_seeds[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_seq_seeds[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
      dst_mtp_info_write_slots[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_mtp_info_write_slots[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
    } else {
      int condval;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval = padding_first_token_positions[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval = 0;
      }
      dst_first_token_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval;
      int condval_1;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_1 = padding_last_valid_offset[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_1 = 0;
      }
      dst_last_valid_offset[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_1;
      int condval_2;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_2 = padding_golden_tokens[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_2 = 0;
      }
      dst_golden_tokens[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_2;
      int condval_3;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_3 = padding_sample_positions[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_3 = 0;
      }
      dst_sample_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_3;
      float condval_4;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_4 = padding_temperatures[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_4 = 0x0p+0f/*0.000000e+00*/;
      }
      dst_temperatures[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_4;
      float condval_5;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_5 = padding_top_ps[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_5 = 0x0p+0f/*0.000000e+00*/;
      }
      dst_top_ps[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_5;
      int condval_6;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_6 = padding_top_ks[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_6 = 0;
      }
      dst_top_ks[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_6;
      uint64_t condval_7;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_7 = padding_seq_seeds[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_7 = (uint64_t)0;
      }
      dst_seq_seeds[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_7;
      int condval_8;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval_8 = padding_mtp_info_write_slots[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval_8 = 0;
      }
      dst_mtp_info_write_slots[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval_8;
    }
  }
}

