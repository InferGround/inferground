#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _store_mtp_info_kernel(const float* confidence, float* confidence_pool, const float* logprobs, const int* logprobs_index, int* logprobs_index_pool, float* logprobs_pool, const int* token_ids, int* token_ids_pool, const int* write_slots, int pool_rows, int req_cnt);
extern "C" __global__ void __launch_bounds__(256, 1) _store_mtp_info_kernel(const float* confidence, float* confidence_pool, const float* logprobs, const int* logprobs_index, int* logprobs_index_pool, float* logprobs_pool, const int* token_ids, int* token_ids_pool, const int* write_slots, int pool_rows, int req_cnt) {
  int req = 0;
  int step = 0;
  int64_t base = (int64_t)0;
  float logprobs_frag[16];
  int logprobs_index_frag[16];
  req = (((int)blockIdx.x) / 3);
  step = (((int)blockIdx.x) % 3);
  cudaGridDependencySynchronize();
  int condval;
  if (((0 <= req) && (req < req_cnt))) {
    condval = write_slots[req];
  } else {
    condval = 0;
  }
  base = (((int64_t)condval) * (int64_t)3);
  int condval_1;
  if (((0 <= req) && (req < req_cnt))) {
    condval_1 = write_slots[req];
  } else {
    condval_1 = 0;
  }
  if (condval_1 != 0) {
    if (step == 0) {
      if (((int)threadIdx.x) < 3) {
        if ((int64_t)0 <= (base + ((int64_t)((int)threadIdx.x)))) {
          if ((base + ((int64_t)((int)threadIdx.x))) < ((int64_t)pool_rows)) {
            int condval_2;
            if (((0 <= req) && (req < req_cnt))) {
              condval_2 = token_ids[((((int64_t)req) * (int64_t)3) + ((int64_t)((int)threadIdx.x)))];
            } else {
              condval_2 = 0;
            }
            token_ids_pool[(base + ((int64_t)((int)threadIdx.x)))] = condval_2;
          }
        }
        if ((int64_t)0 <= (base + ((int64_t)((int)threadIdx.x)))) {
          if ((base + ((int64_t)((int)threadIdx.x))) < ((int64_t)pool_rows)) {
            float condval_3;
            if (((0 <= req) && (req < req_cnt))) {
              condval_3 = confidence[((((int64_t)req) * (int64_t)3) + ((int64_t)((int)threadIdx.x)))];
            } else {
              condval_3 = 0x0p+0f/*0.000000e+00*/;
            }
            confidence_pool[(base + ((int64_t)((int)threadIdx.x)))] = condval_3;
          }
        }
      }
    }
  }
  int condval_4;
  if (((0 <= req) && (req < req_cnt))) {
    condval_4 = write_slots[req];
  } else {
    condval_4 = 0;
  }
  if (condval_4 != 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      float broadcast_var = 0x0p+0f/*0.000000e+00*/;
      ulonglong4 condval_5;
      if (((((0 <= step) && (step < 3)) && (0 <= req)) && (req < req_cnt))) {
        condval_5 = tl::load_global_256(&(*(ulonglong4*)(logprobs + ((((((int64_t)req) * (int64_t)12288) + (((int64_t)step) * (int64_t)4096)) + (((int64_t)i) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))));
      } else {
        condval_5 = make_ulonglong4(*(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var), *(unsigned long long*)&make_float2(broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(logprobs_frag + (i * 8)) = condval_5;
    }
    if ((int64_t)0 <= (base + ((int64_t)step))) {
      #pragma unroll
      for (int i_1 = 0; i_1 < 2; ++i_1) {
        if ((base + ((int64_t)step)) < ((int64_t)pool_rows)) {
          tl::store_global_256(&(*(ulonglong4*)(logprobs_pool + ((((base * (int64_t)4096) + (((int64_t)step) * (int64_t)4096)) + (((int64_t)i_1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))), *(ulonglong4*)(logprobs_frag + (i_1 * 8)));
        }
      }
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      int broadcast_var_1 = 0;
      longlong4 condval_6;
      if (((((0 <= step) && (step < 3)) && (0 <= req)) && (req < req_cnt))) {
        condval_6 = tl::load_global_256(&(*(longlong4*)(logprobs_index + ((((((int64_t)req) * (int64_t)12288) + (((int64_t)step) * (int64_t)4096)) + (((int64_t)i_2) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))));
      } else {
        condval_6 = make_longlong4((long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)), (long long)(((unsigned long long)(unsigned int)(broadcast_var_1)) | ((unsigned long long)(unsigned int)(broadcast_var_1) << 32)));
      }
      *(longlong4*)(logprobs_index_frag + (i_2 * 8)) = condval_6;
    }
    if ((int64_t)0 <= (base + ((int64_t)step))) {
      #pragma unroll
      for (int i_3 = 0; i_3 < 2; ++i_3) {
        if ((base + ((int64_t)step)) < ((int64_t)pool_rows)) {
          tl::store_global_256(&(*(longlong4*)(logprobs_index_pool + ((((base * (int64_t)4096) + (((int64_t)step) * (int64_t)4096)) + (((int64_t)i_3) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)))), *(longlong4*)(logprobs_index_frag + (i_3 * 8)));
        }
      }
    }
  }
}

