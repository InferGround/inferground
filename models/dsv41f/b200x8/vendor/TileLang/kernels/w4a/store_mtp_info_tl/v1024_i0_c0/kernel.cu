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

extern "C" __global__ void _store_mtp_info_kernel(const float* logprobs, float* logprobs_pool, const int* token_ids, int* token_ids_pool, const int* write_slots, int pool_rows, int req_cnt);
extern "C" __global__ void __launch_bounds__(256, 1) _store_mtp_info_kernel(const float* logprobs, float* logprobs_pool, const int* token_ids, int* token_ids_pool, const int* write_slots, int pool_rows, int req_cnt) {
  int req = 0;
  int step = 0;
  int64_t base = (int64_t)0;
  float logprobs_frag[4];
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
      }
    }
  }
  int condval_3;
  if (((0 <= req) && (req < req_cnt))) {
    condval_3 = write_slots[req];
  } else {
    condval_3 = 0;
  }
  if (condval_3 != 0) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    float4 condval_4;
    if (((((0 <= step) && (step < 3)) && (0 <= req)) && (req < req_cnt))) {
      condval_4 = *(float4*)(logprobs + (((((int64_t)req) * (int64_t)3072) + (((int64_t)step) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)));
    } else {
      condval_4 = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
    }
    *(float4*)(logprobs_frag + 0) = condval_4;
    if ((int64_t)0 <= (base + ((int64_t)step))) {
      if ((base + ((int64_t)step)) < ((int64_t)pool_rows)) {
        *(float4*)(logprobs_pool + (((base * (int64_t)1024) + (((int64_t)step) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(float4*)(logprobs_frag + 0);
      }
    }
  }
}

