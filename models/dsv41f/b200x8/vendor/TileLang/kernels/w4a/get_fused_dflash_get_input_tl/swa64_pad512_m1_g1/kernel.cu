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

extern "C" __global__ void _get_fused_dflash_get_input_kernel(const int* ftp, signed char* gate_force_random_out, int* input_ids_out, int* kv_index_out, const int* last_valid_offset, int* newx_slot_mapping_out, const int* positions, int* positions_out, const int* slot_mapping_swa, signed char* valid_token_mask_out, int dflash_block_size, int kv_index_out_shape0, int kv_len, int real_cnt, int total_q, int window_size);
extern "C" __global__ void __launch_bounds__(32, 1) _get_fused_dflash_get_input_kernel(const int* ftp, signed char* gate_force_random_out, int* input_ids_out, int* kv_index_out, const int* last_valid_offset, int* newx_slot_mapping_out, const int* positions, int* positions_out, const int* slot_mapping_swa, signed char* valid_token_mask_out, int dflash_block_size, int kv_index_out_shape0, int kv_len, int real_cnt, int total_q, int window_size) {
  int index[4];
  bool is_valid = (0 <= ftp[((int64_t)((int)blockIdx.x))]);
  int idx = max(ftp[((int64_t)((int)blockIdx.x))], 0);
  int condval;
  if (((idx < total_q) && (0 <= idx))) {
    condval = slot_mapping_swa[((int64_t)idx)];
  } else {
    condval = 0;
  }
  int condval_1;
  if (((idx < total_q) && (0 <= idx))) {
    condval_1 = positions[((int64_t)idx)];
  } else {
    condval_1 = 0;
  }
  int so = (condval - (condval_1 & 63));
  int condval_2;
  if (((idx < total_q) && (0 <= idx))) {
    condval_2 = positions[((int64_t)idx)];
  } else {
    condval_2 = 0;
  }
  int ap = (condval_2 + last_valid_offset[((int64_t)((int)blockIdx.x))]);
  int condval_3;
  if (is_valid) {
    condval_3 = (so + (((ap + ((int)blockIdx.y)) + 1) & 63));
  } else {
    condval_3 = -1;
  }
  newx_slot_mapping_out[((((int64_t)((int)blockIdx.x)) * ((int64_t)dflash_block_size)) + ((int64_t)((int)blockIdx.y)))] = condval_3;
  int condval_4;
  if (is_valid) {
    condval_4 = ((ap + ((int)blockIdx.y)) + 1);
  } else {
    condval_4 = 0;
  }
  positions_out[((((int64_t)((int)blockIdx.x)) * ((int64_t)dflash_block_size)) + ((int64_t)((int)blockIdx.y)))] = condval_4;
  input_ids_out[((((int64_t)((int)blockIdx.x)) * ((int64_t)dflash_block_size)) + ((int64_t)((int)blockIdx.y)))] = 0;
  valid_token_mask_out[((((int64_t)((int)blockIdx.x)) * ((int64_t)dflash_block_size)) + ((int64_t)((int)blockIdx.y)))] = ((signed char)is_valid);
  gate_force_random_out[((((int64_t)((int)blockIdx.x)) * ((int64_t)dflash_block_size)) + ((int64_t)((int)blockIdx.y)))] = (signed char)0;
  cudaGridDependencySynchronize();
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 4; ++i_1) {
      int condval_5;
      if (((is_valid && ((((i * 128) + (i_1 * 32)) + ((int)threadIdx.x)) < kv_len)) && (-1 <= (((((i * 128) + (i_1 * 32)) + ap) + ((int)threadIdx.x)) - window_size)))) {
        condval_5 = (so + ((((((i_1 * 32) + ap) + ((int)threadIdx.x)) + 1) - window_size) & 63));
      } else {
        condval_5 = -1;
      }
      index[i_1] = condval_5;
    }
    if (((((int)blockIdx.x) * dflash_block_size) + ((int)blockIdx.y)) < kv_index_out_shape0) {
      #pragma unroll
      for (int i_2 = 0; i_2 < 4; ++i_2) {
        kv_index_out[((((((((int64_t)((int)blockIdx.x)) * ((int64_t)dflash_block_size)) * (int64_t)512) + (((int64_t)((int)blockIdx.y)) * (int64_t)512)) + (((int64_t)i) * (int64_t)128)) + (((int64_t)i_2) * (int64_t)32)) + ((int64_t)((int)threadIdx.x)))] = index[i_2];
      }
    }
  }
}

