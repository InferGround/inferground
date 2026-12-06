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

extern "C" __global__ void _prepare_v4_decode_metadata_kernel(int* context_lens, const int* cu_seqlens_q, signed char* fix_routing_mask, signed char* gate_force_random, const signed char* is_placeholder, int* klen, int* kv_swa_index_offset_len, int* positions, int* query_indices, const int* seqlens_k, const int* seqlens_q, int* slot_mapping_store_swa, const int* state_block_idx_in, int* state_block_idx_out, signed char* valid_token_mask, int klen_stride, int n_seq, int total_q);
extern "C" __global__ void __launch_bounds__(128, 1) _prepare_v4_decode_metadata_kernel(int* context_lens, const int* cu_seqlens_q, signed char* fix_routing_mask, signed char* gate_force_random, const signed char* is_placeholder, int* klen, int* kv_swa_index_offset_len, int* positions, int* query_indices, const int* seqlens_k, const int* seqlens_q, int* slot_mapping_store_swa, const int* state_block_idx_in, int* state_block_idx_out, signed char* valid_token_mask, int klen_stride, int n_seq, int total_q) {
  cudaGridDependencySynchronize();
  int sk = seqlens_k[((int64_t)((int)blockIdx.x))];
  int sq = seqlens_q[((int64_t)((int)blockIdx.x))];
  int condval;
  if ((((int)blockIdx.x) == 0)) {
    condval = 0;
  } else {
    condval = cu_seqlens_q[(((int64_t)((int)blockIdx.x)) - (int64_t)1)];
  }
  int q_base = condval;
  int state_id = state_block_idx_in[((int64_t)((int)blockIdx.x))];
  bool is_pad = ((bool)is_placeholder[((int64_t)((int)blockIdx.x))]);
  if (((int)threadIdx.x) < 4) {
    if (((int)threadIdx.x) < sq) {
      if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
        positions[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = ((sk + ((int)threadIdx.x)) - sq);
        bool condval_1;
        if (is_pad) {
          condval_1 = (bool)0;
        } else {
          condval_1 = (bool)1;
        }
        valid_token_mask[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = ((signed char)condval_1);
        gate_force_random[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = (signed char)1;
        fix_routing_mask[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = (signed char)0;
        context_lens[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = (((sk + ((int)threadIdx.x)) + 1) - sq);
      }
      if (((q_base + ((int)threadIdx.x)) < klen_stride) && (0 <= (q_base + ((int)threadIdx.x)))) {
        klen[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = ((((sk + ((int)threadIdx.x)) + 1) - sq) >> 2);
      }
      if (((q_base + ((int)threadIdx.x)) < total_q) && (0 <= (q_base + ((int)threadIdx.x)))) {
        kv_swa_index_offset_len[((((int64_t)q_base) * (int64_t)2) + (((int64_t)((int)threadIdx.x)) * (int64_t)2))] = ((state_id * 64) + (max(0, (((sk + ((int)threadIdx.x)) - sq) - 1023)) & 63));
        kv_swa_index_offset_len[(((((int64_t)q_base) * (int64_t)2) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + (int64_t)1)] = min((((sk + ((int)threadIdx.x)) + 1) - sq), 1024);
        slot_mapping_store_swa[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = ((state_id * 64) + (((sk + ((int)threadIdx.x)) - sq) & 63));
        int condval_2;
        if (is_pad) {
          condval_2 = 998244353;
        } else {
          condval_2 = ((int)blockIdx.x);
        }
        query_indices[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = condval_2;
        state_block_idx_out[(((int64_t)q_base) + ((int64_t)((int)threadIdx.x)))] = state_id;
      }
    }
  }
}

